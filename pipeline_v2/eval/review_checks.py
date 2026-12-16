"""Extra checks asked for in the internal review of the paper. Uses only saved scores, embeddings
and features (results/, data_v2/): no binaries, no re-training.

    python eval/review_checks.py                 # writes results/review_checks.md and .json

1. Operating point and FPR uncertainty (main runs): TPR@FPR=1e-3 read off the test ROC curve (as in
   Table 3) and at the VALIDATION threshold, the realised test false positives at that threshold with a
   Clopper-Pearson 95% interval, and a stratified bootstrap 95% interval of each TPR.
2. Paired bootstrap, main runs: MoE+EMBER fused (head + kNN) and head vs LightGBM and FFNN, for both TPR
   definitions - so the abstract's fused number has its own significance test.
3. Benign false positives by source and by 32/64-bit, and malware detection by 32/64-bit, at the
   validation threshold (source / temporal bias).
4. Retrieval significance: per-query tag hit@1 and P@10, MoE+EMBER embedding vs FFNN embedding, per seed
   (exact McNemar on hit@1, paired bootstrap of both differences).
5. Evasion selection bias: the 1,000 sampled test malware, kept (all five versions) vs excluded (no
   section slot): clean detection at the validation threshold, tags, 32/64-bit, size of the program.
6. Evasion with equal starting points: evasion rates on the files that BOTH models detect unchanged
   (from results/evasion_flags.npz), with exact McNemar tests on that subset.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import s3io                                     # noqa: E402
from common.config import load_config                       # noqa: E402
from eval import metrics as M                               # noqa: E402
from eval.evaluate import load as load_data                 # noqa: E402

FPR = 1e-3
B = 1000
OUT = {}
LINES = []


def md(*rows):
    LINES.extend(rows)


def cp_interval(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def tpr_val(y, s, t):
    return float((s[y == 1] >= t).mean())


def boot_idx(y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def fused_scores(run_dir, cfg, D, tr, va, te):
    """Head (temperature-calibrated), kNN and fused score exactly as eval/evaluate.py computes them."""
    from eval.evaluate import retrieval_block
    O = dict(np.load(Path(run_dir) / "outputs.npz", allow_pickle=False))
    y, Y, p, H = D["y"], D["Y_type"], O["prob"], O["h"]
    pc = M.apply_temperature(p, M.fit_temperature(y[va], p[va]))
    _, s_val_knn, s_te_knn, _ = retrieval_block(H, y, Y, tr, va, te, cfg)
    a = max(np.linspace(0, 1, 11),
            key=lambda a: M.detection(y[va], a * pc[va] + (1 - a) * s_val_knn, fprs=())["pr_auc"])
    fused = np.full(len(y), np.nan)
    fused[va] = a * pc[va] + (1 - a) * s_val_knn
    fused[te] = a * pc[te] + (1 - a) * s_te_knn
    return p, fused, H


def main():
    cfg = load_config()
    D, tr, va, te = load_data(cfg, cfg["dataset"]["split_mode"])
    y, Y = D["y"].astype(int), D["Y_type"]
    meta = pd.read_parquet(Path(cfg["dataset"]["local_dir"]) / "meta.parquet")
    assert (meta.sha256.to_numpy() == D["sha256"]).all()
    seeds = cfg["train"]["seeds"]
    R = ROOT / "results"

    # ---------------------------------------------------------------- scores of the main runs
    S, EMB = {}, {}
    for s in seeds:
        for name, d in (("LightGBM", "ember_lgbm"), ("FFNN", "sorel_ffnn")):
            P = np.load(R / "baselines" / d / f"seed{s}" / "preds.npz")
            S[(name, s)] = P["score"].astype(np.float64)
            if "emb" in P:
                EMB[(name, s)] = P["emb"]
        p, f, H = fused_scores(R / "runs" / "e4_moe_full" / f"seed{s}", cfg, D, tr, va, te)
        S[("MoE+EMBER head", s)], S[("MoE+EMBER fused", s)], EMB[("MoE+EMBER", s)] = p, f, H
        _, f3, _ = fused_scores(R / "runs" / "moe_full" / f"seed{s}", cfg, D, tr, va, te)
        S[("MoE three experts fused", s)] = f3
    names = ["LightGBM", "FFNN", "MoE three experts fused", "MoE+EMBER head", "MoE+EMBER fused"]
    yt = y[te]
    n_neg = int((yt == 0).sum())

    # ---------------------------------------------------------------- 1. operating point, FPR uncertainty
    md("## 1. Operating point and FPR uncertainty (main runs, test set)\n",
       f"Test benign files: {n_neg}; FPR target {FPR:g} = {n_neg * FPR:.1f} expected false positives.\n",
       "| Model | seed | TPR@1e-3 test ROC [95% CI] | TPR @ val threshold [95% CI] | FP at val thr | "
       "test FPR at val thr [95% CI] |", "|---|---|---|---|---|---|")
    OUT["operating_point"] = []
    for n in names:
        for s in seeds:
            sc = S[(n, s)]
            t = M.threshold_for_fpr(y[va], sc[va], FPR)
            st = sc[te]
            a_roc, a_val = M.tpr_at_fpr(yt, st, FPR), tpr_val(yt, st, t)
            fp = int((st[yt == 0] >= t).sum())
            rng = np.random.default_rng(s)
            br, bv = [], []
            for _ in range(B):
                i = boot_idx(yt, rng)
                br.append(M.tpr_at_fpr(yt[i], st[i], FPR)); bv.append(tpr_val(yt[i], st[i], t))
            ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))   # noqa: E731
            lo, hi = cp_interval(fp, n_neg)
            r = {"model": n, "seed": s, "tpr_roc": a_roc, "tpr_roc_ci": ci(br), "tpr_valthr": a_val,
                 "tpr_valthr_ci": ci(bv), "fp": fp, "fpr": fp / n_neg, "fpr_ci": [lo, hi]}
            OUT["operating_point"].append(r)
            md(f"| {n} | {s} | {a_roc:.4f} [{r['tpr_roc_ci'][0]:.4f}, {r['tpr_roc_ci'][1]:.4f}] | {a_val:.4f} "
               f"[{r['tpr_valthr_ci'][0]:.4f}, {r['tpr_valthr_ci'][1]:.4f}] | {fp} | {fp / n_neg:.5f} "
               f"[{lo:.5f}, {hi:.5f}] |")

    # ---------------------------------------------------------------- 2. paired bootstrap, main runs
    md("\n## 2. Paired bootstrap on the clean test set (main runs): 95% CI of TPR(A) - TPR(B)\n",
       "| A | B | seed | TPR A (ROC) | TPR B (ROC) | CI, ROC definition | TPR A (val thr) | TPR B (val thr) | "
       "CI, val-threshold definition |", "|---|---|---|---|---|---|---|---|---|")
    OUT["paired_bootstrap"] = []
    for A in ("MoE+EMBER fused", "MoE+EMBER head"):
        for Bn in ("LightGBM", "FFNN"):
            for s in seeds:
                sA, sB = S[(A, s)], S[(Bn, s)]
                tA = M.threshold_for_fpr(y[va], sA[va], FPR); tB = M.threshold_for_fpr(y[va], sB[va], FPR)
                a, b = sA[te], sB[te]
                rng = np.random.default_rng(1000 + s)
                d1, d2 = [], []
                for _ in range(B):
                    i = boot_idx(yt, rng)
                    d1.append(M.tpr_at_fpr(yt[i], a[i], FPR) - M.tpr_at_fpr(yt[i], b[i], FPR))
                    d2.append(tpr_val(yt[i], a[i], tA) - tpr_val(yt[i], b[i], tB))
                c1 = [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]
                c2 = [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]
                r = {"A": A, "B": Bn, "seed": s, "roc": [M.tpr_at_fpr(yt, a, FPR), M.tpr_at_fpr(yt, b, FPR)],
                     "ci_roc": c1, "valthr": [tpr_val(yt, a, tA), tpr_val(yt, b, tB)], "ci_valthr": c2}
                OUT["paired_bootstrap"].append(r)
                md(f"| {A} | {Bn} | {s} | {r['roc'][0]:.4f} | {r['roc'][1]:.4f} | {c1[0]:+.4f} .. {c1[1]:+.4f} | "
                   f"{r['valthr'][0]:.4f} | {r['valthr'][1]:.4f} | {c2[0]:+.4f} .. {c2[1]:+.4f} |")

    # ---------------------------------------------------------------- 3. FP by source and bits
    md("\n## 3. Benign false-positive rate by source and by 32/64-bit; malware TPR by 32/64-bit "
       "(validation threshold, mean over seeds)\n")
    src, bits = meta["source"].astype(str).to_numpy(), meta["bits"].fillna(0).astype(int).to_numpy()
    md("Composition (all splits): " + ", ".join(
        f"{lab} {b}-bit {int(((y == c) & (bits == b)).sum())}" for c, lab in ((1, "malware"), (0, "benign"))
        for b in (32, 64)) + "\n")
    groups = [("source=" + g, (yt == 0) & (src[te] == g)) for g in sorted(set(src[te][yt == 0]))]
    groups += [(f"benign {b}-bit", (yt == 0) & (bits[te] == b)) for b in (32, 64)]
    groups += [(f"malware {b}-bit", (yt == 1) & (bits[te] == b)) for b in (32, 64)]
    md("| Group | n | " + " | ".join(names) + " |", "|---|---" + "|---" * len(names) + "|")
    OUT["by_group"] = {}
    for g, m in groups:
        row = []
        for n in names:
            v = []
            for s in seeds:
                sc = S[(n, s)]
                t = M.threshold_for_fpr(y[va], sc[va], FPR)
                v.append(float((sc[te][m] >= t).mean()) if m.any() else np.nan)
            OUT["by_group"].setdefault(g, {})[n] = v
            row.append(f"{np.mean(v):.4f}")
        md(f"| {g} | {int(m.sum())} | " + " | ".join(row) + " |")
    md("\n_Benign rows are false-positive rates (lower is better); malware rows are detection rates._")

    # ---------------------------------------------------------------- 4. retrieval significance
    md("\n## 4. Retrieval: MoE+EMBER embedding vs FFNN embedding, tagged test malware\n",
       "| seed | n queries | P@1 MoE | P@1 FFNN | McNemar b / c, p | 95% CI of P@1 diff | P@10 MoE | P@10 FFNN | "
       "95% CI of P@10 diff |", "|---|---|---|---|---|---|---|---|---|")
    trva = np.concatenate([tr, va])
    q = te[(y[te] == 1) & (Y[te].sum(1) > 0)]
    OUT["retrieval"] = []

    def rel(E):
        _, I = M.search(M.index_of(E[trva]), E[q], 10)
        return (np.einsum("qkt,qt->qk", Y[trva][I], Y[q]) > 0).astype(float)
    for s in seeds:
        if ("FFNN", s) not in EMB:
            continue
        ra, rb = rel(EMB[("MoE+EMBER", s)]), rel(EMB[("FFNN", s)])
        h_a, h_b = ra[:, 0], rb[:, 0]
        p10a, p10b = ra.mean(1), rb.mean(1)
        bb, cc = int(((h_a == 1) & (h_b == 0)).sum()), int(((h_a == 0) & (h_b == 1)).sum())
        pv = binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0
        rng = np.random.default_rng(2000 + s)
        d1, d10 = [], []
        for _ in range(B):
            i = rng.integers(0, len(q), len(q))
            d1.append(h_a[i].mean() - h_b[i].mean()); d10.append(p10a[i].mean() - p10b[i].mean())
        r = {"seed": s, "n": int(len(q)), "p1": [float(h_a.mean()), float(h_b.mean())], "mcnemar": [bb, cc, float(pv)],
             "ci_p1": [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))],
             "p10": [float(p10a.mean()), float(p10b.mean())],
             "ci_p10": [float(np.percentile(d10, 2.5)), float(np.percentile(d10, 97.5))]}
        OUT["retrieval"].append(r)
        md(f"| {s} | {len(q)} | {r['p1'][0]:.4f} | {r['p1'][1]:.4f} | {bb} / {cc}, {pv:.3g} | "
           f"{r['ci_p1'][0]:+.4f} .. {r['ci_p1'][1]:+.4f} | {r['p10'][0]:.4f} | {r['p10'][1]:.4f} | "
           f"{r['ci_p10'][0]:+.4f} .. {r['ci_p10'][1]:+.4f} |")
    md("\n_b = queries where only MoE+EMBER's nearest neighbour shares a tag; c = only FFNN's._")

    # ---------------------------------------------------------------- 5. evasion selection bias
    flags_p = R / "evasion_flags.npz"
    if flags_p.exists():
        man = s3io.read_parquet(cfg["s3"]["bucket"], "v2/evasion/manifest.parquet", cfg["s3"]["region"],
                                columns=["sha256", "perturb"]).to_pandas()
        sampled = sorted(set(man.sha256))
        Fz = np.load(flags_p, allow_pickle=True)
        kept = set(Fz["sha256"].tolist())
        row_of = {h: i for i, h in enumerate(D["sha256"])}
        rows = np.array([row_of[h] for h in sampled])
        k = np.array([h in kept for h in sampled])
        md(f"\n## 5. Evasion sample: kept (all five versions, n = {int(k.sum())}) vs excluded (n = {int((~k).sum())})\n",
           "| Property | kept | excluded | test |", "|---|---|---|---|")
        OUT["selection"] = {}

        def prop(lbl, v):
            a, b = int(v[k].sum()), int(v[~k].sum())
            p = fisher_exact([[a, k.sum() - a], [b, (~k).sum() - b]])[1]
            OUT["selection"][lbl] = [a / k.sum(), b / (~k).sum(), float(p)]
            md(f"| {lbl} | {a / k.sum():.3f} | {b / (~k).sum():.3f} | Fisher p = {p:.3g} |")
        for n in names:
            v = []
            for s in seeds:
                sc = S[(n, s)]
                v.append(sc[rows] >= M.threshold_for_fpr(y[va], sc[va], FPR))
            prop(f"detected unchanged: {n} (all 3 seeds)", np.all(v, 0))
        prop("64-bit", bits[rows] == 64)
        cols = [str(c) for c in D["cols_type"]]
        for j, c in enumerate(cols):
            prop(f"tag {c}", Y[rows, j] > 0)
        nf = meta["n_funcs"].fillna(0).to_numpy()[rows]
        p = mannwhitneyu(nf[k], nf[~k]).pvalue
        md(f"| functions found (median) | {np.median(nf[k]):.0f} | {np.median(nf[~k]):.0f} | Mann-Whitney p = {p:.3g} |")
        OUT["selection"]["n_funcs_median"] = [float(np.median(nf[k])), float(np.median(nf[~k])), float(p)]

        # ------------------------------------------------------------ 6. equal starting points
        kinds = Fz["perturb"].astype(str)
        sha = Fz["sha256"].astype(str)
        md("\n## 6. Evasion on files that BOTH models detect unchanged (re-trained copies)\n",
           "| A | B | kind | seed | n both detected | evasion A | evasion B | b / c | exact p |",
           "|---|---|---|---|---|---|---|---|---|")
        OUT["equal_start"] = []
        for A, Bn in (("e4_moe_full", "LightGBM"), ("e4_moe_full", "FFNN")):
            for s in seeds:
                ka, kb = f"{A}|{s}", f"{Bn}|{s}"
                if ka not in Fz.files or kb not in Fz.files:
                    continue
                fa, fb = Fz[ka].astype(bool), Fz[kb].astype(bool)
                na = pd.Series(fa[kinds == "none"], index=sha[kinds == "none"])
                nb = pd.Series(fb[kinds == "none"], index=sha[kinds == "none"])
                for kind in ("overlay", "section", "header", "combo"):
                    sel = kinds == kind
                    both = (na.reindex(sha[sel]).to_numpy() & nb.reindex(sha[sel]).to_numpy())
                    ea, eb = both & ~fa[sel], both & ~fb[sel]
                    bb, cc = int((eb & ~ea).sum()), int((ea & ~eb).sum())
                    pv = binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0
                    r = {"A": A, "B": Bn, "kind": kind, "seed": s, "n": int(both.sum()),
                         "ev_A": float(ea.sum() / max(both.sum(), 1)), "ev_B": float(eb.sum() / max(both.sum(), 1)),
                         "b": bb, "c": cc, "p": float(pv)}
                    OUT["equal_start"].append(r)
                    md(f"| {A} | {Bn} | {kind} | {s} | {r['n']} | {r['ev_A']:.3f} | {r['ev_B']:.3f} | {bb} / {cc} | {pv:.3g} |")
        md("\n_p is uncorrected; compare with the Holm threshold used in the paper._")
    else:
        md("\n(results/evasion_flags.npz not found: sections 5 and 6 skipped)")

    # ---------------------------------------------------------------- extraction time per file (for ESWA)
    sec = meta["secs"].dropna().to_numpy()
    md(f"\n## 7. Logged extraction time per file (all views, 32 processes per instance): mean {sec.mean():.1f} s, "
       f"median {np.median(sec):.1f} s, 90th percentile {np.percentile(sec, 90):.1f} s (n = {len(sec)})")
    OUT["extraction_secs"] = [float(sec.mean()), float(np.median(sec)), float(np.percentile(sec, 90))]

    (R / "review_checks.md").write_text("\n".join(LINES) + "\n")
    (R / "review_checks.json").write_text(json.dumps(OUT, indent=1))
    print("\n".join(LINES))
    print("\nwrote results/review_checks.md and results/review_checks.json")


if __name__ == "__main__":
    main()
