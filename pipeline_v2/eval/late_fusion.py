"""Late fusion of the MoE with EMBER+LightGBM: do the MoE's experts (raw bytes,
function semantics, call graph) add detection signal that EMBER does not have?

    python eval/late_fusion.py                       # moe_full + ember_lgbm, seeds from config
    python eval/late_fusion.py --moe abl_single_gate
    python eval/late_fusion.py --moe sorel_ffnn            # CONTROL: second model on the same EMBER features
    python eval/late_fusion.py --moe cfg_gnn               # one structural modality only

score = w * logit(p_moe) + (1 - w) * logit(p_lgbm),  w in {0, 0.05, ..., 1}
w is chosen on VALIDATION (TPR@FPR=1e-3, ties -> PR-AUC) and applied unchanged
to TEST. w = 0 is LightGBM alone, so the fusion can only be credited if
validation actually prefers mixing in the MoE.

Significance: paired bootstrap over test samples (same resample for both
scores) of the difference fused - LightGBM, per seed.

Needs: data_v2/{dataset.npz, splits_<split>.npz},
       results/runs/<moe>/seed<s>/outputs.npz, results/baselines/ember_lgbm/seed<s>/preds.npz
Writes results/late_fusion_<moe>.json and prints a markdown table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config                       # noqa: E402
from eval.metrics import detection, tpr_at_fpr              # noqa: E402

FPRS = (0.001, 0.01)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def pick_w(y_va, a_va, b_va, grid):
    def key(w):
        s = w * a_va + (1 - w) * b_va
        d = detection(y_va, s, fprs=(0.001,))
        return (round(d["tpr@fpr=0.001"], 4), d["pr_auc"])
    return max(grid, key=key)


def bootstrap(y, s1, s0, n=1000, seed=0):
    """95% CI of [metric(s1) - metric(s0)] for TPR@1e-3 and TPR@1e-2, paired resamples."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = {f: [] for f in FPRS}
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])  # stratified
        for f in FPRS:
            diffs[f].append(tpr_at_fpr(y[idx], s1[idx], f) - tpr_at_fpr(y[idx], s0[idx], f))
    out = {}
    for f, d in diffs.items():
        d = np.asarray(d)
        out[f"diff_tpr@fpr={f:g}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)),
                                                                     float(np.percentile(d, 97.5))],
                                      "p_fused_not_better": float((d <= 0).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe", default="moe_full")
    ap.add_argument("--baseline", default="ember_lgbm")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config()
    seeds = args.seeds or cfg["train"]["seeds"]
    d = Path(cfg["dataset"]["local_dir"])
    y = np.load(d / "dataset.npz")["y"].astype(int)
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)

    rows, per_seed = {"LightGBM": [], args.moe: [], "Fused": []}, {}
    for s in seeds:
        bp = ROOT / "results" / "baselines" / args.moe / f"seed{s}" / "preds.npz"
        if bp.exists():          # control: another baseline in place of the MoE (e.g. sorel_ffnn, cfg_gnn)
            O = np.load(bp)
            p_other = O["score"].astype(np.float64)
            if np.isnan(p_other).any():          # GIN: no graph -> fall back to LightGBM's score
                p_other = np.where(np.isnan(p_other), np.load(ROOT / "results" / "baselines" / args.baseline
                                                              / f"seed{s}" / "preds.npz")["score"], p_other)
        else:
            O = np.load(ROOT / "results" / "runs" / args.moe / f"seed{s}" / "outputs.npz")
            p_other = O["prob"]
        P = np.load(ROOT / "results" / "baselines" / args.baseline / f"seed{s}" / "preds.npz")
        assert str(O["fingerprint"]) == str(P["fingerprint"]), "the two models were run on different datasets"
        split = str(O["split"])
        S = np.load(d / f"splits_{split}.npz")
        va, te = S["val_idx"], S["test_idx"]
        a, b = logit(p_other), logit(P["score"])
        w = float(pick_w(y[va], a[va], b[va], grid))
        fused = w * a + (1 - w) * b
        res = {"w_moe": w}
        for name, sc in (("LightGBM", b), (args.moe, a), ("Fused", fused)):
            m = detection(y[te], sc[te], y_val=y[va], s_val=sc[va], fprs=FPRS)
            res[name] = m
            rows[name].append(m)
        res["bootstrap_fused_minus_lgbm"] = bootstrap(y[te], fused[te], b[te], n=args.boot, seed=s)
        per_seed[s] = res
        bs = res["bootstrap_fused_minus_lgbm"]["diff_tpr@fpr=0.001"]
        print(f"seed {s}: w_moe={w:.2f}  TPR@1e-3 LGBM {res['LightGBM']['tpr@fpr=0.001']:.4f} -> "
              f"fused {res['Fused']['tpr@fpr=0.001']:.4f}  (diff 95% CI {bs['ci95'][0]:+.4f} .. {bs['ci95'][1]:+.4f})",
              flush=True)

    keys = [("tpr@fpr=0.001", "TPR@1e-3"), ("tpr@fpr=0.01", "TPR@1e-2"),
            ("test_tpr@valthr_fpr=0.001", "TPR @ val-thr 1e-3"), ("test_fpr@valthr_fpr=0.001", "FPR @ val-thr 1e-3"),
            ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    lines = [f"\n## Late fusion: {args.moe} + {args.baseline} (w chosen on validation)\n",
             "| Model | " + " | ".join(k[1] for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, ms in rows.items():
        cells = []
        for k, _ in keys:
            v = np.array([m[k] for m in ms], float)
            cells.append(f"{v.mean():.4f} ± {v.std():.4f}" if len(v) > 1 else f"{v.mean():.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    ws = [per_seed[s]["w_moe"] for s in seeds]
    lines.append(f"\nMoE weight chosen on validation per seed: {ws}")
    lines.append("Fused - LightGBM, TPR@1e-3, paired bootstrap 95% CI per seed: " + "; ".join(
        f"seed {s}: {per_seed[s]['bootstrap_fused_minus_lgbm']['diff_tpr@fpr=0.001']['ci95'][0]:+.4f}"
        f" .. {per_seed[s]['bootstrap_fused_minus_lgbm']['diff_tpr@fpr=0.001']['ci95'][1]:+.4f}" for s in seeds))
    table = "\n".join(lines)
    print(table)
    out = ROOT / "results" / f"late_fusion_{args.moe}.json"
    out.write_text(json.dumps({"moe": args.moe, "baseline": args.baseline, "per_seed": per_seed,
                               "table_md": table}, indent=1, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
