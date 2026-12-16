"""Evasion robustness: detection of test malware before / after static,
functionality-preserving perturbations (common/perturb.py), for every model at
its own operating point (threshold set on VALIDATION for FPR = 1e-3).

    python eval/evasion_eval.py                       # reads v2/evasion/{features,emb_safe}/ from S3
    python eval/evasion_eval.py --local DIR           # features*.parquet + safe*.parquet in DIR (tests)

Models (whatever is present):
  LightGBM, FFNN     re-trained copies with saved weights in results/evasion_models/
                     (python baselines/ember_lgbm.py --seed S --out results/evasion_models, same for FFNN)
  MalConv2 zero-shot the released checkpoint's own logit
  MoE runs           results/runs/<name>/seed*/model.pt: moe_full, e4_moe_full, expert_malconv,
                     expert_safe, expert_graph, e4_expert_ember
  Ensembles          LightGBM+FFNN and LightGBM+FFNN+MoE, logit weights chosen on VALIDATION

Reported on the samples where every kind was applied and featurised (PE + EMBER ok):
  detection rate per kind (malware still flagged), and evasion rate per kind
  = share of samples flagged in their unmodified version ("none") but missed after the change.

Paired significance (PAIRS below):
  evasion   exact McNemar test per seed and kind on the same files: b = files that evade B but
            not A, c = files that evade A but not B; Holm-Bonferroni correction over all tests
  clean     paired, class-stratified bootstrap (1000x) of the TPR@FPR=1e-3 difference A - B on the
            full clean test set
Writes results/evasion.json, results/evasion.md and per-file flags in results/evasion_flags.npz.

On the Mac (no binaries needed: features are read from S3), first fetch the saved weights:
  aws s3 sync s3://<bucket>/v2/results/ results/ --exclude "*" --include "runs/*/seed*/model.pt" \
      --include "evasion_models/*/seed*/model.*"
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
from common import s3io                                     # noqa: E402
from common.config import load_config                       # noqa: E402
from common.perturb import KINDS                            # noqa: E402
from eval.fusion_gain import best_fusion, logit             # noqa: E402
from eval.metrics import threshold_for_fpr, tpr_at_fpr      # noqa: E402
from model.moe import MoE                                   # noqa: E402
from model.train_moe import ember_transform, standardise    # noqa: E402

MOE_RUNS = ["moe_full", "e4_moe_full", "expert_malconv", "expert_safe", "expert_graph", "e4_expert_ember"]
# (A, B): is A more robust / as accurate as B?
PAIRS = [("e4_moe_full", "LightGBM"), ("e4_moe_full", "FFNN"), ("e4_moe_full", "moe_full"),
         ("LightGBM + FFNN + e4_moe_full", "LightGBM + FFNN"), ("LightGBM + FFNN + moe_full", "LightGBM + FFNN")]
FEAT_COLS = ["sha256", "perturb", "perturb_ok", "ok_pe", "ok_ember", "ember", "malconv", "malconv_logit", "ldp", "n2v"]


def read_evasion(cfg, local):
    if local:
        F = pd.concat([pq.read_table(p, columns=FEAT_COLS).to_pandas() for p in sorted(Path(local).glob("features*.parquet"))])
        Sf = pd.concat([pq.read_table(p).to_pandas() for p in sorted(Path(local).glob("safe*.parquet"))])
    else:
        b, r = cfg["s3"]["bucket"], cfg["s3"]["region"]
        F = pd.concat([s3io.read_parquet(b, k, r, columns=FEAT_COLS).to_pandas()
                       for k in sorted(s3io.list_keys(b, "v2/evasion/features/", r)) if k.endswith(".parquet")])
        Sf = pd.concat([s3io.read_parquet(b, k, r, columns=["sha256", "perturb", "safe"]).to_pandas()
                        for k in sorted(s3io.list_keys(b, "v2/evasion/emb_safe/", r)) if k.endswith(".parquet")])
    F = F.merge(Sf[["sha256", "perturb", "safe"]], on=["sha256", "perturb"], how="left")
    return F.reset_index(drop=True)


def stack(col, dim):
    m = np.array([v is not None and len(v) == dim for v in col], np.float32)
    E = np.zeros((len(col), dim), np.float32)
    for i, v in enumerate(col):
        if m[i]:
            E[i] = np.asarray(v, np.float32)
    return E, m


def moe_scores(run_dir, cfg, D, ev, tr, Xg):
    """Forward the saved MoE on dataset rows + evasion rows with the exact training-time transforms."""
    a = json.loads((run_dir / "log.json").read_text())["args"]
    g = "ldp" if a["graph_expert"] == "ldp" else "n2v"
    cat = lambda k: np.concatenate([D[k], ev[k]])                                  # noqa: E731
    experts = [cat("E_malconv"), cat("E_safe"), cat(f"E_{g}")]
    masks = np.stack([cat("m_malconv"), cat("m_safe"), cat(f"m_{g}")], 1).astype(np.float32)
    if a.get("ember_expert"):
        experts.append(Xg)
        masks = np.concatenate([masks, np.ones((len(masks), 1), np.float32)], 1)
    G = {"masks": masks, "ember": Xg}.get(a["gate_input"], None)
    G = np.concatenate([Xg, masks], 1) if G is None else G
    experts = [standardise(E, masks[:, i], tr) for i, E in enumerate(experts)]
    model = MoE(G.shape[1], [E.shape[1] for E in experts], cfg["train"]["d_common"], a["fusion"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(G), 4096):
            o = model(torch.from_numpy(G[s:s + 4096]), [torch.from_numpy(E[s:s + 4096]) for E in experts],
                      torch.from_numpy(masks[s:s + 4096]))
            out.append(torch.softmax(o["bin_logits"], -1)[:, 1].numpy())
    p = np.concatenate(out)
    return p[:len(D["y"])], p[len(D["y"]):]


def ffnn_scores(model_pt, D, X):
    from sorel_ffnn import PENetwork
    ck = torch.load(model_pt, map_location="cpu", weights_only=False)
    m = PENetwork(X.shape[1], ck["n_tags"], counts=ck["counts"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    with torch.no_grad():
        p = np.concatenate([torch.sigmoid(m(torch.from_numpy(X[s:s + 4096]))["malware"]).numpy()
                            for s in range(0, len(X), 4096)])
    return p[:len(D["y"])], p[len(D["y"]):]


def lgbm_scores(model_txt, D, ev):
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(model_txt))
    return b.predict(D["X_ember"]), b.predict(ev["X_ember"])


def main():
    global KINDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=None)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS),
                    help="keep samples that have all of these kinds (e.g. none overlay header: no section slot "
                         "needed, so almost all 1,000 samples stay)")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. nosection")
    args = ap.parse_args()
    KINDS = tuple(args.kinds)
    assert KINDS[0] == "none", "the first kind must be none (the control)"
    sfx = f"_{args.tag}" if args.tag else ""
    cfg = load_config()
    seeds = args.seeds or cfg["train"]["seeds"]
    d = Path(cfg["dataset"]["local_dir"])
    D = dict(np.load(d / "dataset.npz"))
    S = np.load(d / f"splits_{cfg['dataset']['split_mode']}.npz")
    tr, va = S["train_idx"], S["val_idx"]
    y = D["y"].astype(int)
    row_of = {s: i for i, s in enumerate(D["sha256"])}

    F = read_evasion(cfg, args.local)
    fails = F.groupby("perturb").apply(lambda g: int((g.perturb_ok == False).sum())).to_dict()   # noqa: E712
    F = F[(F.perturb_ok == True) & F.ok_pe & F.ok_ember & F.perturb.isin(KINDS)].reset_index(drop=True)  # noqa: E712
    full = F.groupby("sha256").perturb.nunique()
    keep_sha = set(full[full == len(KINDS)].index)                     # every kind available
    F = F[F.sha256.isin(keep_sha)].reset_index(drop=True)
    ev = {"X_ember": np.stack(F.ember.map(lambda v: np.asarray(v, np.float32)).to_numpy())}
    ev["E_malconv"], ev["m_malconv"] = stack(F.malconv, D["E_malconv"].shape[1])
    ev["E_safe"], ev["m_safe"] = stack(F.safe, D["E_safe"].shape[1])
    ev["E_ldp"], ev["m_ldp"] = stack(F.ldp, D["E_ldp"].shape[1])
    ev["E_n2v"], ev["m_n2v"] = stack(F.n2v, D["E_n2v"].shape[1])
    ev["malconv_logit"] = F.malconv_logit.fillna(0).to_numpy(np.float32)
    orig_rows = np.array([row_of[s] for s in F.sha256])
    kinds = F.perturb.to_numpy()
    print(f"{len(keep_sha)} malware with all {len(KINDS)} versions featurised; perturbation failures: {fails}",
          flush=True)

    rates = {}                       # model -> kind -> [per-seed detection rate]
    evade = {}                       # model -> kind -> [per-seed evasion rate]
    flags, clean = {}, {}            # (model, seed) -> per-row flags on F / scores on the dataset
    Xg = ember_transform(np.concatenate([D["X_ember"], ev["X_ember"]]), tr)   # shared by FFNN and MoE

    def record(name, s_val_all, s_ev, seed):
        t = threshold_for_fpr(y[va], s_val_all[va], 1e-3)
        flag = s_ev >= t
        flags[(name, seed)] = flag
        clean[(name, seed)] = np.asarray(s_val_all, np.float64)
        det_none = pd.Series(flag[kinds == "none"], index=F.sha256[kinds == "none"])
        rates.setdefault(name, {}).setdefault("original", []).append(float((s_val_all[orig_rows[kinds == "none"]] >= t).mean()))
        for k in KINDS:
            sel = kinds == k
            rates[name].setdefault(k, []).append(float(flag[sel].mean()))
            if k != "none":
                was = det_none.reindex(F.sha256[sel]).to_numpy()
                evade.setdefault(name, {}).setdefault(k, []).append(float((was & ~flag[sel]).sum() / max(was.sum(), 1)))

    for s in seeds:
        scores = {}
        em = ROOT / "results" / "evasion_models"
        if (em / "ember_lgbm" / f"seed{s}" / "model.txt").exists():
            scores["LightGBM"] = lgbm_scores(em / "ember_lgbm" / f"seed{s}" / "model.txt", D, ev)
        if (em / "sorel_ffnn" / f"seed{s}" / "model.pt").exists():
            scores["FFNN"] = ffnn_scores(em / "sorel_ffnn" / f"seed{s}" / "model.pt", D, Xg)
        for run in MOE_RUNS:
            # re-trained copies (tools/retrain_from_log.py); results/runs/*/model.pt in S3 may be an early
            # checkpoint (fixed s3sync bug), so it is only used as a fallback
            rd = ROOT / "results" / "evasion_models" / "runs" / run / f"seed{s}"
            if not (rd / "model.pt").exists():
                rd = ROOT / "results" / "runs" / run / f"seed{s}"
                if (rd / "model.pt").exists():
                    print(f"WARNING: {run}/seed{s} scored with results/runs weights (may be stale)", flush=True)
            if (rd / "model.pt").exists():
                scores[run] = moe_scores(rd, cfg, D, ev, tr, Xg)
        if s == seeds[0]:
            sig = lambda z: 1 / (1 + np.exp(-z))                                     # noqa: E731
            scores["MalConv2 zero-shot"] = (sig(D["malconv_logit"]), sig(ev["malconv_logit"]))
        # ensembles: logit weights on VALIDATION
        for combo in (["LightGBM", "FFNN"], ["LightGBM", "FFNN", "moe_full"], ["LightGBM", "FFNN", "e4_moe_full"]):
            if not all(c in scores for c in combo):
                continue
            Zd = np.stack([logit(scores[c][0]) for c in combo], 1)
            Ze = np.stack([logit(scores[c][1]) for c in combo], 1)
            w = best_fusion(Zd[va], y[va], len(combo))
            scores[" + ".join(combo)] = (Zd @ w, Ze @ w)
        for name, (sd, se) in scores.items():
            record(name, sd, se, s)
        print(f"seed {s}: scored {list(scores)}", flush=True)

    def ms(v):
        v = np.asarray(v, float)
        return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else f"{v.mean():.3f}"
    cols = ["original", *KINDS]
    lines = [f"Test malware: {len(keep_sha)} (all {len(KINDS)} versions featurised). Operating point: each model's "
             f"validation threshold for FPR = 1e-3. Perturbation failures (not applicable): {fails}\n",
             "### Detection rate (share of malware still flagged)\n",
             "| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += [f"| {n} | " + " | ".join(ms(r[c]) for c in cols) + " |" for n, r in rates.items()]
    ek = [k for k in KINDS if k != "none"]
    lines += ["\n### Evasion rate (flagged when unmodified, missed after the change)\n",
              "| Model | " + " | ".join(ek) + " |", "|---" * (len(ek) + 1) + "|"]
    lines += [f"| {n} | " + " | ".join(ms(r[k]) for k in ek) + " |" for n, r in evade.items()]
    lines.append("\n_`original` = the dataset's own features for the same files; `none` = re-extracted unmodified "
                 "files (should match `original`)._")

    # ---------------- paired significance
    te = S["test_idx"]
    sha_k = {k: F.sha256[kinds == k].to_numpy() for k in KINDS}

    def evaded(name, seed, k):
        f = flags[(name, seed)]
        none = pd.Series(f[kinds == "none"], index=sha_k["none"])
        return none.reindex(sha_k[k]).to_numpy() & ~f[kinds == k]

    tests = []
    for A, B in PAIRS:
        for seed in seeds:
            if (A, seed) not in flags or (B, seed) not in flags:
                continue
            for k in KINDS[1:]:
                eA, eB = evaded(A, seed, k), evaded(B, seed, k)
                b, c = int((eB & ~eA).sum()), int((eA & ~eB).sum())    # b: only B fooled, c: only A fooled
                pv = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
                tests.append({"A": A, "B": B, "seed": seed, "kind": k, "b_only_B_evaded": b,
                              "c_only_A_evaded": c, "p": float(pv)})
    order = np.argsort([t["p"] for t in tests])                       # Holm-Bonferroni
    m, running = len(tests), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running
    lines += ["\n### Paired tests: evasion (exact McNemar per seed, Holm-corrected over all tests)\n",
              "b = files that evade B but not A; c = files that evade A but not B. A is more robust when b > c "
              "and p_holm < 0.05.\n",
              "| A | B | kind | " + " | ".join(f"seed {sd}: b / c, p_holm" for sd in seeds) + " |",
              "|---" * (3 + len(seeds)) + "|"]
    for A, B in PAIRS:
        for k in KINDS[1:]:
            cells = []
            for seed in seeds:
                t = next((t for t in tests if (t["A"], t["B"], t["kind"], t["seed"]) == (A, B, k, seed)), None)
                cells.append(f"{t['b_only_B_evaded']} / {t['c_only_A_evaded']}, {t['p_holm']:.3g}" if t else "n/a")
            if any(c != "n/a" for c in cells):
                lines.append(f"| {A} | {B} | {k} | " + " | ".join(cells) + " |")

    boot = []
    yt = y[te]
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    for A, B in PAIRS:
        for seed in seeds:
            if (A, seed) not in clean or (B, seed) not in clean:
                continue
            sA, sB = clean[(A, seed)][te], clean[(B, seed)][te]
            rng = np.random.default_rng(seed)
            diffs = []
            for _ in range(1000):
                i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                diffs.append(tpr_at_fpr(yt[i], sA[i], 1e-3) - tpr_at_fpr(yt[i], sB[i], 1e-3))
            boot.append({"A": A, "B": B, "seed": seed,
                         "tpr_A": float(tpr_at_fpr(yt, sA, 1e-3)), "tpr_B": float(tpr_at_fpr(yt, sB, 1e-3)),
                         "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]})
    lines += ["\n### Paired test: clean test set, TPR@FPR=1e-3 difference A - B (bootstrap 95% CI)\n",
              "| A | B | seed | TPR A | TPR B | 95% CI of A - B |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['A']} | {r['B']} | {r['seed']} | {r['tpr_A']:.4f} | {r['tpr_B']:.4f} | "
              f"{r['ci95'][0]:+.4f} .. {r['ci95'][1]:+.4f} |" for r in boot]
    lines.append("\n_All models here are re-trained copies with saved weights (results/evasion_models), "
                 "so their clean numbers can differ slightly from the main tables._")
    np.savez_compressed(ROOT / "results" / f"evasion_flags{sfx}.npz", sha256=F.sha256.to_numpy(), perturb=kinds,
                        **{f"{n}|{sd}": f for (n, sd), f in flags.items()})
    md = "\n".join(lines)
    print(md)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"evasion{sfx}.md").write_text(md + "\n")
    (ROOT / "results" / f"evasion{sfx}.json").write_text(json.dumps({"n": len(keep_sha), "failures": fails,
                                                               "detection": rates, "evasion": evade,
                                                               "mcnemar": tests, "clean_bootstrap": boot},
                                                              indent=1))
    print(f"wrote results/evasion{sfx}.md and results/evasion{sfx}.json")


if __name__ == "__main__":
    main()
