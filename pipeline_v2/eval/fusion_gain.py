"""Does the MoE add detection signal on top of an EMBER-only ensemble?

    python eval/fusion_gain.py                                   # A = lgbm+ffnn, B = lgbm+ffnn+moe_full
    python eval/fusion_gain.py --base ember_lgbm sorel_ffnn --add moe_full

A = best logit-weighted fusion of the --base models, B = same plus --add.
Weights live on a simplex grid (step 0.05) and are chosen on VALIDATION
(TPR@FPR=1e-3, ties -> PR-AUC); test is touched once. B can only win if
validation gives the added model a non-zero weight.

Also reports error overlap at the 1e-3 operating point (thresholds from VAL):
of the test malware that LightGBM misses, how many each other model catches.

Model names: a folder in results/baselines/ (preds.npz, 'score') or results/runs/ (outputs.npz, 'prob').
Writes results/fusion_gain_<add>.json.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config                       # noqa: E402
from eval.metrics import detection, threshold_for_fpr, tpr_at_fpr   # noqa: E402


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def load_score(name, seed, fallback=None):
    b = ROOT / "results" / "baselines" / name / f"seed{seed}" / "preds.npz"
    if b.exists():
        z = np.load(b)
        s = z["score"].astype(np.float64)
    else:
        z = np.load(ROOT / "results" / "runs" / name / f"seed{seed}" / "outputs.npz")
        s = z["prob"].astype(np.float64)
    if np.isnan(s).any() and fallback is not None:
        s = np.where(np.isnan(s), fallback, s)
    return s, str(z["split"]), str(z["fingerprint"])


def simplex(k, step=0.05):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)], float) / n


def best_fusion(Z_va, y_va, k):
    def key(w):
        d = detection(y_va, Z_va @ w, fprs=(0.001,))
        return (round(d["tpr@fpr=0.001"], 4), d["pr_auc"])
    return max(simplex(k), key=key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", default=["ember_lgbm", "sorel_ffnn"])
    ap.add_argument("--add", default="moe_full")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config()
    seeds = args.seeds or cfg["train"]["seeds"]
    d = Path(cfg["dataset"]["local_dir"])
    y = np.load(d / "dataset.npz")["y"].astype(int)
    names = args.base + [args.add]
    out, rowsA, rowsB = {}, [], []

    for s in seeds:
        ref, split, fp = load_score(names[0], s)
        cols = [logit(ref)]
        for n in names[1:]:
            sc, sp, f2 = load_score(n, s, fallback=ref)
            assert f2 == fp and sp == split, f"{n} was run on a different dataset/split"
            cols.append(logit(sc))
        Z = np.stack(cols, 1)
        S = np.load(d / f"splits_{split}.npz")
        va, te = S["val_idx"], S["test_idx"]
        kA = len(args.base)
        wA = best_fusion(Z[va, :kA], y[va], kA)
        wB = best_fusion(Z[va], y[va], kA + 1)
        sA, sB = Z[:, :kA] @ wA, Z @ wB
        mA = detection(y[te], sA[te], y_val=y[va], s_val=sA[va])
        mB = detection(y[te], sB[te], y_val=y[va], s_val=sB[va])
        rowsA.append(mA); rowsB.append(mB)

        # paired, class-stratified bootstrap of B - A
        rng = np.random.default_rng(s)
        yt, a_te, b_te = y[te], sA[te], sB[te]
        pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
        diffs = []
        for _ in range(args.boot):
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            diffs.append(tpr_at_fpr(yt[i], b_te[i], 1e-3) - tpr_at_fpr(yt[i], a_te[i], 1e-3))
        diffs = np.asarray(diffs)
        ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

        # error overlap at the val-chosen 1e-3 threshold of each single model
        caught = {}
        for j, n in enumerate(names):
            t = threshold_for_fpr(y[va], Z[va, j], 1e-3)
            caught[n] = Z[te, j] >= t
        mal = yt == 1
        missed_ref = mal & ~caught[names[0]]
        overlap = {n: {"catches_of_ref_misses": int((missed_ref & caught[n]).sum()),
                       "ref_misses": int(missed_ref.sum())} for n in names[1:]}

        out[s] = {"w_base": wA.tolist(), "w_with_add": wB.tolist(), "base": mA, "with_add": mB,
                  "diff_tpr@1e-3": {"mean": float(diffs.mean()), "ci95": ci,
                                    "p_not_better": float((diffs <= 0).mean())},
                  "error_overlap_vs_" + names[0]: overlap}
        ov = ", ".join(f"{n} catches {v['catches_of_ref_misses']}/{v['ref_misses']}" for n, v in overlap.items())
        print(f"seed {s}: weights base {np.round(wA, 2).tolist()} -> +{args.add} {np.round(wB, 2).tolist()} | "
              f"TPR@1e-3 {mA['tpr@fpr=0.001']:.4f} -> {mB['tpr@fpr=0.001']:.4f} "
              f"(diff CI {ci[0]:+.4f} .. {ci[1]:+.4f}) | of {names[0]} misses: {ov}", flush=True)

    def ms(rows, k):
        v = np.array([r[k] for r in rows])
        return f"{v.mean():.4f} ± {v.std():.4f}"
    keys = ["tpr@fpr=0.001", "test_tpr@valthr_fpr=0.001", "test_fpr@valthr_fpr=0.001", "tpr@fpr=0.01", "pr_auc"]
    print(f"\n| Fusion | " + " | ".join(keys) + " |\n" + "|---" * (len(keys) + 1) + "|")
    print(f"| {' + '.join(args.base)} | " + " | ".join(ms(rowsA, k) for k in keys) + " |")
    print(f"| {' + '.join(names)} | " + " | ".join(ms(rowsB, k) for k in keys) + " |")
    p = ROOT / "results" / f"fusion_gain_{args.add}.json"
    p.write_text(json.dumps({"base": args.base, "add": args.add, "per_seed": out}, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
