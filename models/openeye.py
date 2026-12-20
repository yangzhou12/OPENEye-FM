"""OpenEye pretraining model — a vision-language retinal foundation model.

``VitEye`` pairs a DINOv2 ViT-B/14 image encoder with a frozen Sentence-BERT text
encoder. The disease prompts (one per class) are encoded once into a fixed "book" of
text embeddings. A QFormer cross-attends image patches with book-projected queries;
the fused features are scored by similarity against the book to produce one logit per
disease class.

The released ``OpenEye.pth`` disease weights load exactly into this model. The
checkpoint also contains an (untrained) sign branch and auxiliary tensors from the original
training code; those keys are unused here and are simply ignored when loading with
``strict=False``.
"""

import json
import os
from functools import partial
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from timm.models.vision_transformer import VisionTransformer

# Default label-prompt book (``<repo>/labels/openeye_labels.json``).
_DEFAULT_LABEL_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "labels", "openeye_labels.json",
)


# =============================================================================
# QFormer
# =============================================================================

class QFormerDecoderLayer(nn.Module):
    """A QFormer decoder layer: query self-attention, query-to-image cross-attention,
    and a feed-forward network, with pre-layer normalization."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
    ):
        super().__init__()
        self.norm_first = norm_first

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        if activation == "gelu":
            self.activation = F.gelu
        elif activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args: ``tgt`` queries (B, Q, d_model), ``memory`` image features (B, M, d_model).
        Returns the updated queries and the cross-attention weights."""
        if self.norm_first:
            tgt_norm = self.norm1(tgt)
            tgt2 = self.self_attn(tgt_norm, tgt_norm, tgt_norm, need_weights=False)[0]
            tgt = tgt + self.dropout1(tgt2)

            tgt_norm = self.norm2(tgt)
            tgt2, attn_weights = self.multihead_attn(tgt_norm, memory, memory, need_weights=True)
            tgt = tgt + self.dropout2(tgt2)

            tgt_norm = self.norm3(tgt)
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt_norm))))
            tgt = tgt + self.dropout3(tgt2)
        else:
            tgt2 = self.self_attn(tgt, tgt, tgt, need_weights=False)[0]
            tgt = self.norm1(tgt + self.dropout1(tgt2))
            tgt2, attn_weights = self.multihead_attn(tgt, memory, memory, need_weights=True)
            tgt = self.norm2(tgt + self.dropout2(tgt2))
            tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
            tgt = self.norm3(tgt + self.dropout3(tgt2))
        return tgt, attn_weights


class QFormer(nn.Module):
    """Projects image features to a hidden space and fuses them with text queries
    through a stack of :class:`QFormerDecoderLayer`."""

    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList([
            QFormerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                activation="gelu",
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        inputs: torch.Tensor,
        query_embeddings: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Args: ``inputs`` (B, M, input_dim) image features, ``query_embeddings``
        (B, Q, hidden_dim). Returns the fused query features, optionally with the
        per-layer cross-attention weights."""
        memory = self.input_projection(inputs)
        attn_weights_list = []
        for layer in self.layers:
            query_embeddings, attn_weights = layer(query_embeddings, memory)
            attn_weights_list.append(attn_weights)
        query_features = self.final_norm(query_embeddings)
        if return_attn_weights:
            return query_features, attn_weights_list
        return query_features


# =============================================================================
# VitEye
# =============================================================================

class VitEye(nn.Module):
    """Vision-Transformer OpenEye model with a single image–text disease head.

    The image encoder emits a CLS token plus patch tokens. A QFormer cross-attends the
    patches with queries derived from the label book; the QFormer output is fused with the
    CLS token and scored by similarity against the book, giving one logit per class.
    """

    def __init__(
        self,
        bert_cache_dir: Optional[str] = None,
        label_json: Optional[Union[str, dict]] = None,
        **kwargs,
    ):
        super().__init__()

        # --- Frozen Sentence-BERT text encoder + label book -------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # cache_folder=None lets sentence-transformers resolve/download the public
        # 'all-MiniLM-L6-v2' weights from its default cache / HuggingFace hub.
        self.sent_bert = SentenceTransformer("all-MiniLM-L6-v2", cache_folder=bert_cache_dir).to(device)
        for param in self.sent_bert.parameters():
            param.requires_grad = False

        if label_json is None:
            label_json = _DEFAULT_LABEL_JSON
        if isinstance(label_json, str):
            with open(label_json, "r") as f:
                label_json = json.load(f)
        # Plain tensor attribute (not a buffer/param): recomputed at init from the frozen
        # text encoder, so it is intentionally absent from the checkpoint state_dict.
        self.disease_book = self.create_book(label_json).to(device)

        # --- Image encoder ----------------------------------------------------------
        self.encoder = VisionTransformer(**kwargs)
        input_dim = self.encoder.embed_dim   # 768 for ViT-B
        hidden_dim = 384                      # Sentence-BERT embedding dim

        # --- Disease head -----------------------------------------------------------
        self.q_former = QFormer(input_dim=input_dim, hidden_dim=hidden_dim, num_heads=8, num_layers=2)
        self.disease_book_proj = nn.Linear(384, hidden_dim)
        self.image_disease_proj = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, input_dim + hidden_dim),
            nn.LayerNorm(input_dim + hidden_dim),
            nn.GELU(),
            nn.Linear(input_dim + hidden_dim, hidden_dim),
        )

        # Initialize every child except the frozen Sentence-BERT (which would otherwise
        # have its pretrained weights wiped).
        for name, child in self.named_children():
            if name == "sent_bert":
                continue
            child.apply(self._init_weights)

    def create_book(self, label_json: dict) -> torch.Tensor:
        """Encode ``"<label>: <description>"`` prompts into a text-embedding book."""
        prompts = [f"{key}: {label_json[key]}" for key in label_json]
        with torch.no_grad():
            book = self.sent_bert.encode(prompts, convert_to_tensor=True)
        # .encode() runs under inference mode; clone to a normal tensor so the book can be
        # consumed by the autograd graph during training.
        return book.clone()

    @torch.no_grad()
    def encode_prompts(self, prompts_per_class: List[List[str]]) -> torch.Tensor:
        """Encode arbitrary label prompts into a text book for zero-shot scoring.

        ``prompts_per_class`` holds one list of prompt strings per output class. Each
        class's prompts are encoded through the same frozen Sentence-BERT that produced
        ``disease_book`` and mean-pooled, yielding a ``(num_classes, 384)`` book that can
        be passed straight to ``forward(images, book=...)`` for a new label set.
        """
        device = next(self.sent_bert.parameters()).device
        vectors = []
        for prompts in prompts_per_class:
            emb = self.sent_bert.encode(prompts, convert_to_tensor=True).to(device).float()
            vectors.append(emb.mean(dim=0))
        return torch.stack(vectors, dim=0).clone()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
            nn.init.normal_(module.out_proj.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, images: torch.Tensor, return_heatmap: bool = False,
                book: Optional[torch.Tensor] = None):
        """Returns ``disease_logits`` of shape ``(B, num_classes)``.

        ``book`` overrides the default label book (``self.disease_book``) — pass a
        ``(num_classes, 384)`` tensor from :meth:`encode_prompts` for zero-shot scoring
        against a new label set. With ``return_heatmap=True`` returns
        ``(disease_logits, heatmaps)``, where heatmaps are the upsampled QFormer
        cross-attention maps (one per class).
        """
        B = images.shape[0]
        image_size = images.shape[-2:]
        book = (self.disease_book if book is None else book).to(images.device)

        x = self.encoder.forward_features(images)
        if x.dim() == 4:
            x = torch.flatten(x, start_dim=1, end_dim=2)

        cls_token = x[:, 0]
        patch_embeddings = x[:, self.encoder.num_prefix_tokens:]

        # QFormer cross-attends patches with book-derived queries, then fuses with the CLS token.
        queries = self.disease_book_proj(book).unsqueeze(0).expand(B, -1, -1)
        feats, attn_weights_list = self.q_former(patch_embeddings, queries, return_attn_weights=True)
        cls_expanded = cls_token.unsqueeze(1).expand(-1, feats.shape[1], -1)
        fused = self.image_disease_proj(torch.cat([cls_expanded, feats], dim=-1))
        disease_logits = (fused * book.unsqueeze(0)).sum(dim=-1)

        if return_heatmap:
            attn_avg = attn_weights_list[-1]  # (B, num_queries, num_patches)
            num_patches = patch_embeddings.shape[1]
            gh = gw = int(num_patches ** 0.5)  # assume a square patch grid
            heatmaps = attn_avg.view(B, -1, gh, gw)
            heatmaps = F.interpolate(heatmaps, size=image_size, mode="bicubic", align_corners=False)
            B_, num_queries, _, _ = heatmaps.shape
            flat = heatmaps.view(B_, num_queries, -1)
            hmin = flat.min(dim=2, keepdim=True)[0].view(B_, num_queries, 1, 1)
            hmax = flat.max(dim=2, keepdim=True)[0].view(B_, num_queries, 1, 1)
            heatmaps = (heatmaps - hmin) / (hmax - hmin + 1e-8)
            return disease_logits, heatmaps

        return disease_logits

    def get_disease_heatmap(self, images: torch.Tensor, disease_indices: Union[int, List[int]]) -> torch.Tensor:
        """Average the QFormer attention heatmaps for the given class indices."""
        if isinstance(disease_indices, int):
            disease_indices = [disease_indices]
        max_idx = self.disease_book.shape[0] - 1
        for idx in disease_indices:
            if idx > max_idx:
                raise ValueError(f"Class index {idx} out of range (max: {max_idx})")
        _, heatmaps = self.forward(images, return_heatmap=True)
        return heatmaps[:, disease_indices].mean(dim=1)


# =============================================================================
# Model factory
# =============================================================================

def vit_base_dinov2(**kwargs) -> VitEye:
    """OpenEye ViT-B/14 with 4 register tokens (DINOv2 ``lvd142m`` backbone).

    This is the architecture of the released ``OpenEye.pth``. Scores come from the text
    book, so the timm classification head is unused; it is omitted unless ``num_classes`` is
    given (the checkpoint's unused head weights are then simply ignored when loading).
    Average pooling (``global_pool="avg"``) is the released configuration and the default.
    """
    kwargs.setdefault("num_classes", 0)
    kwargs.setdefault("global_pool", "avg")
    return VitEye(
        patch_size=14,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        reg_tokens=4,
        no_embed_class=True,
        init_values=1e-5,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
