"""Novelty-aware triage and results by novelty level: MoE vs EMBER-based models.

    python eval/novelty_analysis.py                 # moe_full vs sorel_ffnn / ember_lgbm, seeds from config

Part 1 - Triage comparison. Each detector runs at its own operating point
(threshold set on VALIDATION for FPR = 1e-3). We send the X% "riskiest" test
files to a sandbox and ask how many of the detector's errors that removes.
Riskiness signals:
  confidence          distance of the score from the threshold (standard abstention)
  novelty <emb>       1 - cosine to the nearest train+val sample in that embedding
                      (MoE h, FFNN penultimate layer, and a model-free EMBER-PCA space)
  confidence + novelty  rank average of the two
Question: does MoE-embedding novelty find errors better than FFNN-embedding novelty,
and does it add to plain confidence?

Part 2 - Results by novelty level. Test malware is binned by a model-neutral
novelty (EMBER-PCA distance to the training set) and by first-seen date; per bin:
malware recall of each detector at its val threshold, benign FPR, and behaviour-tag
micro-F1 (heads and kNN on embeddings, thresholds chosen on validation).

Needs data_v2/{dataset.npz, splits_*.npz, meta.parquet}, results/runs/<moe>/seed*/outputs.npz,
results/baselines/{sorel_ffnn,ember_lgbm}/seed*/preds.npz. Writes results/novelty_analysis.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.config import load_config                       # noqa: E402
from eval import metrics as M                               # noqa: E402

COVS = (0.95, 0.9, 0.8)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def novelty(E, ref, q):
    D, _ = M.search(M.index_of(E[ref]), E[q], 1)
    return 1 - D[:, 0].astype(np.float64)


def tagged(idx, y, Y):
    return idx[(y[idx] == 1) & (Y[idx].sum(1) > 0)]


def ms(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "n/a"
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def table(title, header, rows):
    out = [f"\n### {title}\n", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe", default="moe_full")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--pca", type=int, default=128)
    args = ap.parse_args()
    cfg = load_config()
    seeds = args.seeds or cfg["train"]["seeds"]
    d = Path(cfg["dataset"]["local_dir"])
    Dz = np.load(d / "dataset.npz")
    y, Y = Dz["y"].astype(int), Dz["Y_type"].astype(float)
    split = str(np.load(ROOT / "results" / "runs" / args.moe / f"seed{seeds[0]}" / "outputs.npz")["split"])
    S = np.load(d / f"splits_{split}.npz")
    tr, va, te = S["train_idx"], S["val_idx"], S["test_idx"]
    trva = np.concatenate([tr, va])
    k = cfg["eval"]["knn_k"]

    # ---- model-free novelty: EMBER (sign-log, z-scored on train) -> PCA fit on train
    print("EMBER-PCA novelty ...", flush=True)
    X = Dz["X_ember"].astype(np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    pca = PCA(n_components=args.pca, svd_solver="randomized", random_state=0).fit(X[tr])
    Ep = pca.transform(X).astype(np.float32)
    del X
    nov_ember = novelty(Ep, trva, te)

    # ---- first-seen date for test malware (meta.parquet is row-aligned with dataset.npz)
    meta = pd.read_parquet(d / "meta.parquet")
    assert (meta["sha256"].to_numpy() == Dz["sha256"]).all(), "meta.parquet not aligned with dataset.npz"
    first_seen = pd.to_numeric(meta["first_seen"], errors="coerce").to_numpy(np.float64)

    te_mal, te_ben = te[y[te] == 1], te[y[te] == 0]
    pos = {int(i): j for j, i in enumerate(te)}
    pos_mal = np.array([pos[int(i)] for i in te_mal]); pos_ben = np.array([pos[int(i)] for i in te_ben])
    q_e = np.quantile(nov_ember[pos_mal], [0.25, 0.5, 0.75])
    bin_nov_mal = np.digitize(nov_ember[pos_mal], q_e)
    qb = np.quantile(nov_ember[pos_ben], [0.25, 0.5, 0.75])
    bin_nov_ben = np.digitize(nov_ember[pos_ben], qb)
    fs = first_seen[te_mal]
    q_t = np.nanquantile(fs, [0.25, 0.5, 0.75]) if np.isfinite(fs).any() else None
    bin_time = np.where(np.isfinite(fs), np.digitize(fs, q_t), -1) if q_t is not None else None
    BINS = ["Q1 (least novel)", "Q2", "Q3", "Q4 (most novel)"]

    triage = {}              # (detector, signal) -> {auroc: [], cov: {c: []}}
    recall_nov, recall_time, fpr_nov, tag_nov = {}, {}, {}, {}
    for s in seeds:
        O = np.load(ROOT / "results" / "runs" / args.moe / f"seed{s}" / "outputs.npz")
        F = np.load(ROOT / "results" / "baselines" / "sorel_ffnn" / f"seed{s}" / "preds.npz")
        L = np.load(ROOT / "results" / "baselines" / "ember_lgbm" / f"seed{s}" / "preds.npz")
        assert str(O["fingerprint"]) == str(F["fingerprint"]) == str(L["fingerprint"]) == str(Dz["fingerprint"])
        H, Ef = O["h"].astype(np.float32), F["emb"].astype(np.float32)
        nov_moe, nov_ffnn = novelty(H, trva, te), novelty(Ef, trva, te)
        dets = {"LightGBM": L["score"].astype(np.float64), "FFNN": F["score"].astype(np.float64),
                "MoE": O["prob"].astype(np.float64)}
        for dn, sc in dets.items():
            t = M.threshold_for_fpr(y[va], sc[va], 1e-3)
            pred = (sc[te] >= t).astype(int)
            err = (pred != y[te]).astype(int)
            conf = -np.abs(logit(sc[te]) - logit(t))
            sig = {"confidence": conf, "novelty (MoE h)": nov_moe, "novelty (FFNN emb)": nov_ffnn,
                   "novelty (EMBER-PCA, model-free)": nov_ember,
                   "confidence + novelty (MoE h)": rankdata(conf) + rankdata(nov_moe),
                   "confidence + novelty (FFNN emb)": rankdata(conf) + rankdata(nov_ffnn)}
            for sn, v in sig.items():
                r = triage.setdefault((dn, sn), {"auroc": [], "removed": {c: [] for c in COVS}, "n_err": []})
                r["auroc"].append(roc_auc_score(err, v) if 0 < err.sum() < len(err) else np.nan)
                r["n_err"].append(int(err.sum()))
                order = np.argsort(-v)                       # riskiest first
                for c in COVS:
                    sent = order[: int(round((1 - c) * len(order)))]
                    r["removed"][c].append(err[sent].sum() / max(err.sum(), 1))
            # part 2: recall / FPR per bin at the val threshold
            for b in range(4):
                recall_nov.setdefault((dn, b), []).append(pred[pos_mal][bin_nov_mal == b].mean())
                fpr_nov.setdefault((dn, b), []).append(pred[pos_ben][bin_nov_ben == b].mean())
                if bin_time is not None:
                    recall_time.setdefault((dn, b), []).append(pred[pos_mal][bin_time == b].mean())

        # tags per novelty bin: heads + kNN on embeddings, thresholds on VAL
        qv, qt = tagged(va, y, Y), tagged(te, y, Y)
        qt_bin = np.digitize(nov_ember[[pos[int(i)] for i in qt]], q_e)
        tag_scores = {}
        for name, T in (("FFNN tag head", F["tag_scores"]), ("LightGBM per-tag", L["tag_scores"])):
            tag_scores[name] = (M.select_threshold(Y[qv], T[qv]), T[qt])
        for name, E in (("kNN on MoE h", H), ("kNN on FFNN emb", Ef)):
            thr = M.select_threshold(Y[qv], M.knn_tag_scores(E[tr], Y[tr], E[qv], k))
            tag_scores[name] = (thr, M.knn_tag_scores(E[trva], Y[trva], E[qt], k))
        for name, (thr, st) in tag_scores.items():
            for b in range(4):
                sel = qt_bin == b
                tag_nov.setdefault((name, b), []).append(M.multilabel(Y[qt][sel], st[sel], thr)["micro_f1"])
        print(f"seed {s} done", flush=True)

    # ---------------- report
    out_md = [f"# Novelty analysis ({args.moe}, seeds {seeds}, split {split})"]
    for dn in ("LightGBM", "FFNN", "MoE"):
        rows = []
        for (d_, sn), r in triage.items():
            if d_ != dn:
                continue
            rows.append([sn, ms(r["auroc"])] + [ms(r["removed"][c]) for c in COVS])
        n_err = triage[(dn, "confidence")]["n_err"]
        out_md.append(table(f"Triage for {dn} at its val threshold (FPR 1e-3); test errors per seed: {n_err}",
                            ["Signal", "Error AUROC", "errors removed, 5% sent", "10% sent", "20% sent"], rows))
    out_md.append(table("Malware recall by model-free novelty quartile (EMBER-PCA)", ["Detector"] + BINS,
                        [[dn] + [ms(recall_nov[(dn, b)]) for b in range(4)] for dn in ("LightGBM", "FFNN", "MoE")]))
    out_md.append(table("Benign FPR by novelty quartile", ["Detector"] + BINS,
                        [[dn] + [ms(fpr_nov[(dn, b)]) for b in range(4)] for dn in ("LightGBM", "FFNN", "MoE")]))
    if recall_time:
        out_md.append(table("Malware recall by first-seen quartile", ["Detector", "Q1 (oldest)", "Q2", "Q3", "Q4 (newest)"],
                            [[dn] + [ms(recall_time[(dn, b)]) for b in range(4)] for dn in ("LightGBM", "FFNN", "MoE")]))
    names = sorted({n for n, _ in tag_nov})
    out_md.append(table("Behaviour-tag micro-F1 by novelty quartile (tagged test malware)", ["Model"] + BINS,
                        [[n] + [ms(tag_nov[(n, b)]) for b in range(4)] for n in names]))
    md = "\n".join(out_md)
    print(md)
    js = {"triage": {f"{a} | {b}": {"auroc": r["auroc"], "removed": {str(c): v for c, v in r["removed"].items()}}
                     for (a, b), r in triage.items()},
          "recall_by_novelty": {f"{a} | {b}": v for (a, b), v in recall_nov.items()},
          "fpr_by_novelty": {f"{a} | {b}": v for (a, b), v in fpr_nov.items()},
          "recall_by_time": {f"{a} | {b}": v for (a, b), v in recall_time.items()},
          "tags_by_novelty": {f"{a} | {b}": v for (a, b), v in tag_nov.items()}, "table_md": md}
    p = ROOT / "results" / "novelty_analysis.json"
    p.write_text(json.dumps(js, indent=1, default=float))
    (ROOT / "results" / "novelty_analysis.md").write_text(md)
    print(f"\nwrote {p} and results/novelty_analysis.md")


if __name__ == "__main__":
    main()
