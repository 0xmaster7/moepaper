"""Work chunks for the evasion-robustness experiment (run on the Mac: only metadata,
no binaries are downloaded).

    python data/03_evasion_manifest.py                 # 1000 test malware x 5 kinds -> 10 chunks
    python data/03_evasion_manifest.py --n 1000 --donors 8

Selects --n TEST-split malware (seeded, among samples whose original features
are complete: PE + EMBER + radare2), and --donors benign TRAIN-split files whose
bytes are used as the benign payload (train only, so no test information leaks).
Every sample appears once per kind in common/perturb.KINDS; "none" is the control
that re-extracts the unmodified file.

Writes to S3: v2/evasion/manifest.parquet and v2/evasion/chunks/chunk_00000.parquet ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import s3io                                     # noqa: E402
from common.config import load_config                       # noqa: E402
from common.perturb import KINDS                            # noqa: E402

PREFIX = "v2/evasion/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--donors", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="print the selection, upload nothing")
    args = ap.parse_args()
    cfg = load_config()
    bucket, region = cfg["s3"]["bucket"], cfg["s3"]["region"]
    d = Path(cfg["dataset"]["local_dir"])
    D = np.load(d / "dataset.npz")
    sha, y = D["sha256"], D["y"].astype(int)
    S = np.load(d / f"splits_{cfg['dataset']['split_mode']}.npz")
    meta = pd.read_parquet(d / "meta.parquet")
    assert (meta["sha256"].to_numpy() == sha).all(), "meta.parquet not aligned with dataset.npz"
    complete = meta["ok_r2"].fillna(False).to_numpy(bool)

    rng = np.random.default_rng(args.seed)
    te, tr = S["test_idx"], S["train_idx"]
    cand = te[(y[te] == 1) & complete[te]]
    pick = np.sort(rng.choice(cand, size=min(args.n, len(cand)), replace=False))
    ben_tr = tr[y[tr] == 0]
    if "source" in meta.columns:                     # Microsoft system files: the most typical benign bytes
        win = ben_tr[meta["source"].to_numpy()[ben_tr] == "windows"]
        ben_tr = win if len(win) >= args.donors else ben_tr
    donors = np.sort(rng.choice(ben_tr, size=args.donors, replace=False))

    man = s3io.read_parquet(bucket, cfg["s3"]["manifests_prefix"] + "all.parquet", region).to_pandas()
    man = man.set_index("sha256")
    donor_uris = ",".join(man.loc[sha[donors], "s3_uri"].tolist())
    base = man.loc[sha[pick]].reset_index()
    rows = pd.concat([base.assign(perturb=k, donor_uris=donor_uris) for k in KINDS], ignore_index=True)
    rows = rows.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)   # mix kinds across chunks
    print(f"{len(pick)} test malware x {len(KINDS)} kinds = {len(rows)} rows; donors: {len(donors)} benign train files")
    print(rows.groupby("perturb").size().to_string())
    if args.dry_run:
        return
    s3io.write_parquet(pa.Table.from_pandas(rows, preserve_index=False), bucket, PREFIX + "manifest.parquet", region)
    for i in range(0, len(rows), args.chunk):
        s3io.write_parquet(pa.Table.from_pandas(rows.iloc[i:i + args.chunk], preserve_index=False),
                           bucket, f"{PREFIX}chunks/chunk_{i // args.chunk:05d}.parquet", region)
    print(f"wrote s3://{bucket}/{PREFIX}manifest.parquet and {-(-len(rows) // args.chunk)} chunks")


if __name__ == "__main__":
    main()
