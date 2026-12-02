#!/usr/bin/env python3
"""Pull a few OpenSDI images out of a shard exactly as shipped: no resize, no re-encode.

The training and test images were all squashed to 512x512 and re-saved at JPEG q90
(convert_opensdi.py), so every AI image on disk has already been through the step
that predict_mask_head.py --raw skips. To ask whether --raw still catches fakes,
this keeps the shard's own bytes. Two caveats: the images keep OpenSDI's own
encoder fingerprint (the converter documents it separates edited from original),
and a few hundred images from one generator say nothing about others.

Usage: venv-linux/bin/python tools/native_extract.py --shards 63 66 --per-shard 200
"""
import argparse
import collections
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "dataset_builder", "tools"))
from convert_opensdi import class_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data_sources/native_check")
    ap.add_argument("--shards", type=int, nargs="+", required=True)
    ap.add_argument("--repo", default="nebula/OpenSDI_train")
    ap.add_argument("--split", default="sd15")
    ap.add_argument("--total-shards", type=int, default=70)
    ap.add_argument("--per-shard", type=int, default=200)
    ap.add_argument("--cache", default=os.path.expanduser("~/opensdi_probe"))
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    counts, sizes = collections.Counter(), collections.defaultdict(collections.Counter)
    for n in a.shards:
        name = f"data/{a.split}-{n:05d}-of-{a.total_shards:05d}.parquet"
        local = os.path.join(a.cache, name)
        if not os.path.exists(local):
            print(f"fetching shard {n} ...", flush=True)
            local = hf_hub_download(a.repo, name, repo_type="dataset", local_dir=a.cache)
        wrote = 0
        for batch in pq.ParquetFile(local).iter_batches(batch_size=16, columns=["key", "image"]):
            for rec in batch.to_pylist():
                cls = class_of(rec["key"])
                if cls is None:
                    continue
                blob = rec["image"]
                blob = blob["bytes"] if isinstance(blob, dict) else blob
                with Image.open(io.BytesIO(blob)) as im:
                    fmt, size = im.format, im.size
                stem = os.path.splitext(os.path.basename(str(rec["key"])))[0]
                d = os.path.join(a.out, cls)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{stem}.{fmt.lower()}"), "wb") as f:
                    f.write(blob)           # the shard's own bytes
                counts[cls] += 1
                sizes[cls][(fmt, size)] += 1
                wrote += 1
                if wrote >= a.per_shard:
                    break
            if wrote >= a.per_shard:
                break
        print(f"shard {n}: wrote {wrote}", flush=True)
        os.remove(local)
    print(dict(counts))
    for c, s in sizes.items():
        print(c, dict(s.most_common(4)))


if __name__ == "__main__":
    main()
