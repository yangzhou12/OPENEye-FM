#!/bin/bash
# Linear-probe OpenEye across the fundus benchmarks (frozen backbone, head only).
# Thin wrapper around finetune.sh with MODE=linprobe.
set -euo pipefail
MODE=linprobe exec "$(dirname "${BASH_SOURCE[0]}")/finetune.sh" "$@"
