#!/usr/bin/env python
"""Rebuild OPENEye-Data from the public source datasets.

Download each dataset listed in the README, unpack it under <raw_root>/<dataset>/ (the folder name
is the `dataset` value in labels/openeye_labels.csv), then run:

    python scripts/build_openeye_data.py --raw_root /path/to/raw --data_path /path/to/OPENEye-Data

Every manifest row is located in its download by `source_path` and written to
<data_path>/<dataset>/<image_path>, the layout the training code reads. `source_path` is matched
as the trailing part of a file's path, so an extra parent folder from unpacking does not matter.
A `source_path` without an extension matches any extension, and `a;b` lists alternative copies of
the same photograph. Files are copied when the format is unchanged and re-encoded otherwise
(e.g. PNG/TIFF -> JPEG). Rows that cannot be found are listed in <data_path>/missing.csv.
"""
import argparse
import csv
import filecmp
import os
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

csv.field_size_limit(sys.maxsize)
SAME_FORMAT = [{'.jpg', '.jpeg'}, {'.tif', '.tiff'}]


def ext(p):
    return os.path.splitext(p)[1].lower()


def same_format(a, b):
    return ext(a) == ext(b) or any(ext(a) in s and ext(b) in s for s in SAME_FORMAT)


def index_files(root):
    """Map lower-case filename and filename stem to the relative paths that carry them."""
    by_name, by_stem = defaultdict(list), defaultdict(list)
    for d, _, files in os.walk(root, followlinks=True):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), root).replace(os.sep, '/')
            by_name[f.lower()].append(rel)
            by_stem[os.path.splitext(f)[0].lower()].append(rel)
    return by_name, by_stem


def identical(root, paths):
    first = os.path.join(root, paths[0])
    return all(filecmp.cmp(first, os.path.join(root, p), shallow=False) for p in paths[1:])


def resolve(source_path, by_name, by_stem, root):
    """Return (relative path, status). status is 'found' when the whole source_path matches the end of
    one file's path, 'by_name' when only the file name matches and exactly one file carries it (the
    download's folder layout differs from the recorded one), else 'missing' or 'ambiguous'.
    Several matches count as one when they are byte-identical copies (e.g. a download unpacked twice)."""
    status, fallback = 'missing', None
    for cand in source_path.split(';'):
        cand = cand.strip().replace('\\', '/').lower()
        base = cand.rsplit('/', 1)[-1]
        pool = by_name.get(base, []) if ext(base) else by_stem.get(base, [])
        if not ext(base):                       # extensionless id: compare without extensions
            hits = [p for p in pool if ('/' + os.path.splitext(p)[0].lower()).endswith('/' + cand)]
        else:
            hits = [p for p in pool if ('/' + p.lower()).endswith('/' + cand)]
        if len(hits) == 1 or (len(hits) > 1 and identical(root, hits)):
            return sorted(hits)[0], 'found'
        if len(hits) > 1:
            status = 'ambiguous'
        elif fallback is None and pool and (len(pool) == 1 or identical(root, pool)):
            fallback = sorted(pool)[0]
    if status == 'missing' and fallback:
        return fallback, 'by_name'
    return None, status


def write(src, dst, link):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if same_format(src, dst):
        if link:
            try:
                os.link(src, dst)
                return
            except OSError:
                pass
        shutil.copyfile(src, dst)
    else:
        from PIL import Image
        with Image.open(src) as im:
            im.convert('RGB').save(dst, quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw_root', required=True, help='folder holding one unpacked download per dataset')
    ap.add_argument('--data_path', required=True, help='output root; the --data_path used for pretraining')
    ap.add_argument('--manifest', default=os.path.join(os.path.dirname(__file__), '..', 'labels', 'openeye_labels.csv'))
    ap.add_argument('--datasets', nargs='*', help='only these datasets (default: all)')
    ap.add_argument('--raw', nargs='*', default=[], metavar='DATASET=PATH',
                    help='use PATH instead of <raw_root>/<DATASET> for a dataset')
    ap.add_argument('--check', action='store_true', help='locate the source files only; write nothing')
    ap.add_argument('--link', action='store_true', help='hard-link unchanged files instead of copying')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    override = dict(kv.split('=', 1) for kv in args.raw)
    rows = defaultdict(list)
    with open(args.manifest, newline='') as f:
        for r in csv.DictReader(f):
            if not args.datasets or r['dataset'] in args.datasets:
                rows[r['dataset']].append((r['image_path'], r['source_path']))

    jobs, missing, total = [], [], Counter()
    cols = ('found', 'by_name', 'missing', 'ambiguous')
    print(f"{'dataset':18s} {'rows':>7s}" + ''.join(f'{c:>10s}' for c in cols))
    for ds in sorted(rows, key=str.lower):
        root = override.get(ds, os.path.join(args.raw_root, ds))
        by_name, by_stem = index_files(root) if os.path.isdir(root) else ({}, {})
        c = Counter()
        for image_path, source_path in rows[ds]:
            rel, status = resolve(source_path, by_name, by_stem, root)
            c[status] += 1
            if rel:
                jobs.append((os.path.join(root, rel), os.path.join(args.data_path, ds, image_path)))
            else:
                missing.append((ds, image_path, source_path, status))
        note = '' if os.path.isdir(root) else f'  (no folder {root})'
        print(f'{ds:18s} {len(rows[ds]):7d}' + ''.join(f'{c[k]:10d}' for k in cols) + note)
        total.update(c)
        total['rows'] += len(rows[ds])
    print(f"{'TOTAL':18s} {total['rows']:7d}" + ''.join(f'{total[k]:10d}' for k in cols))
    if total['by_name']:
        print("by_name: matched on the file name alone because the download's folders differ from "
              "source_path; check those datasets were downloaded from the source in the README.")

    if not args.check:
        os.makedirs(args.data_path, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(lambda j: write(*j, args.link), jobs), 1):
                if i % 20000 == 0 or i == len(jobs):
                    print(f'written {i}/{len(jobs)}', flush=True)
    if missing:
        out = os.path.join(args.data_path if not args.check else '.', 'missing.csv')
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'image_path', 'source_path', 'status'])
            w.writerows(missing)
        print(f'{len(missing)} rows not found; listed in {out}')
        sys.exit(1)
    print('OPENEye-Data is complete.')


if __name__ == '__main__':
    main()
