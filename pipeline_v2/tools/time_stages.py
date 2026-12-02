"""Per-stage cost per file for the paper's cost table (ESWA). Run on the EC2 box, never on a laptop.

Times every stage of the deployed pipeline, one file at a time, single process and single thread,
on a random sample of test files (both classes). Files are streamed from S3 into memory and only
parsed/disassembled, never executed (same code path as extract/worker.py).

    python tools/time_stages.py --n 300 --out results/timing.md
    python tools/time_stages.py --n 20 --no-safe          # quick check without TensorFlow

Stages: S3 fetch | header views | EMBER features | MalConv2 embedding | radare2 (aaa -> aa fallback)
| SAFE embedding (frozen safe.pb) | degree profile | MoE forward | FAISS 20-NN search.
MoE and FAISS timings depend only on tensor shapes, so they use random weights / random vectors
of the real sizes (102,043 indexed files x 256-d).
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extract"))
from common import ember_feats, graph_feats, pe_parity, s3io   # noqa: E402
from common.config import REPO, load_config                     # noqa: E402
import worker as W                                              # noqa: E402

STAGES = ["fetch", "views", "ember", "malconv", "radare2", "safe", "ldp", "moe", "faiss"]


def summary(df):
    rows = []
    for s in STAGES:
        x = df[s].dropna()
        if len(x):
            rows.append((s, len(x), x.mean(), x.median(), x.quantile(0.9)))
    tot = df[[s for s in STAGES if s != "fetch"]].sum(1)
    rows.append(("total (excl. fetch)", len(tot), tot.mean(), tot.median(), tot.quantile(0.9)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-safe", action="store_true")
    ap.add_argument("--out", default="results/timing.md")
    args = ap.parse_args()

    cfg = load_config()
    ex = cfg["extract"]
    W._init(cfg, str(REPO / "safe_final" / "data" / "i2v" / "word2id.json"))
    import torch
    torch.set_num_threads(1)

    safe = None
    if not args.no_safe:
        sys.path.insert(0, str(ROOT / "embed"))
        from embed_safe import MAX_INS, SafeModel
        safe = SafeModel(REPO / "safe_final" / "data" / "safe.pb")

    from model.moe import MoE
    moe = MoE(2572, [256, 100, 95, 2568], 256, "dual_gate").eval()
    import faiss
    faiss.omp_set_num_threads(1)
    index = faiss.IndexFlatIP(256)
    base = np.random.default_rng(0).normal(size=(102_043, 256)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    index.add(base)

    m = s3io.read_parquet(cfg["s3"]["bucket"], cfg["s3"]["manifests_prefix"] + "all.parquet", cfg["s3"]["region"])
    m = m[m.part == "test"].sample(args.n, random_state=args.seed)

    recs = []
    for i, row in enumerate(m.to_dict("records")):
        t = {"label": int(row["label"])}
        t0 = time.perf_counter()
        raw = s3io.get_sample_bytes(row, cfg["s3"]["region"])
        t["fetch"] = time.perf_counter() - t0
        t["size_mb"] = len(raw) / 1e6
        if not pe_parity.is_pe(raw):
            continue
        t0 = time.perf_counter()
        mv, av = pe_parity.model_view(raw), pe_parity.analysis_view(raw)
        t["views"] = time.perf_counter() - t0
        del raw

        t0 = time.perf_counter()
        ember = ember_feats.feature_vector(mv, ex["ember_extractor"])
        t["ember"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        W.malconv_embed(W._G["malconv"], mv, ex["malconv_max_bytes"], cfg["embed"]["malconv_layer"])
        t["malconv"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        fd, path = tempfile.mkstemp(dir=W.SHM)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(av)
            res = {"ok": False}
            for level, tmo in zip(ex["r2_levels"], ex["r2_timeouts_s"]):
                res = W._run_r2(path, level, tmo, ex["max_functions"], ex["safe_max_instructions"])
                if res.get("ok") and res.get("functions"):
                    break
        finally:
            os.unlink(path)
        t["radare2"] = time.perf_counter() - t0
        t["r2_ok"] = bool(res.get("ok") and res.get("functions"))

        if t["r2_ok"]:
            funcs = res["functions"]
            if safe is not None:
                t0 = time.perf_counter()
                X, L = [], []
                for f in funcs:
                    ids, _ = W._token_ids(f["tokens"])
                    ids = ids[:MAX_INS]
                    if ids:
                        r = np.zeros(MAX_INS, np.int32)
                        r[:len(ids)] = ids
                        X.append(r)
                        L.append(len(ids))
                if X:
                    X, L = np.stack(X), np.asarray(L, np.int32)
                    for s in range(0, len(X), 512):
                        safe(X[s:s + 512], L[s:s + 512])
                t["safe"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            names, Xn, ei = graph_feats.build_graph(funcs, res["cg_edges"])
            graph_feats.ldp_embedding(Xn, ei, ex["ldp_bins"])
            t["ldp"] = time.perf_counter() - t0
            t["n_funcs"] = len(funcs)

        g = torch.randn(1, 2572)
        experts = [torch.randn(1, d) for d in (256, 100, 95, 2568)]
        masks = torch.ones(1, 4)
        t0 = time.perf_counter()
        with torch.no_grad():
            moe(g, experts, masks)
        t["moe"] = time.perf_counter() - t0

        q = np.random.default_rng(i).normal(size=(1, 256)).astype(np.float32)
        q /= np.linalg.norm(q)
        t0 = time.perf_counter()
        index.search(q, 20)
        t["faiss"] = time.perf_counter() - t0
        recs.append(t)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{args.n} done", flush=True)

    df = pd.DataFrame(recs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out).with_suffix(".csv"), index=False)
    lines = [f"Per-file cost, single CPU thread, n = {len(df)} test files "
             f"({int((df.label == 1).sum())} malware, {int((df.label == 0).sum())} benign); "
             f"median file size {df.size_mb.median():.2f} MB; radare2 succeeded on {df.r2_ok.mean():.3f}.",
             "", "| Stage | n | mean (s) | median (s) | 90th percentile (s) |", "|---|---|---|---|---|"]
    for s, n, a, b, c in summary(df):
        lines.append(f"| {s} | {n} | {a:.4f} | {b:.4f} | {c:.4f} |")
    lines += ["", f"CPU: {open('/proc/cpuinfo').read().split('model name')[1].split(':')[1].splitlines()[0].strip()}"]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
