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
Writes results/evasion.json and results/evasion.md.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
from common import s3io                                     # noqa: E402
from common.config import load_config                       # noqa: E402
from common.perturb import KINDS                            # noqa: E402
from eval.fusion_gain import best_fusion, logit             # noqa: E402
from eval.metrics import threshold_for_fpr                  # noqa: E402
from model.moe import MoE                                   # noqa: E402
from model.train_moe import ember_transform, standardise    # noqa: E402

MOE_RUNS = ["moe_full", "e4_moe_full", "expert_malconv", "expert_safe", "expert_graph", "e4_expert_ember"]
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


def moe_scores(run_dir, cfg, D, ev, tr):
    """Forward the saved MoE on dataset rows + evasion rows with the exact training-time transforms."""
    a = json.loads((run_dir / "log.json").read_text())["args"]
    g = "ldp" if a["graph_expert"] == "ldp" else "n2v"
    cat = lambda k: np.concatenate([D[k], ev[k]])                                  # noqa: E731
    experts = [cat("E_malconv"), cat("E_safe"), cat(f"E_{g}")]
    masks = np.stack([cat("m_malconv"), cat("m_safe"), cat(f"m_{g}")], 1).astype(np.float32)
    Xg = ember_transform(cat("X_ember"), tr)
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


def ffnn_scores(model_pt, D, ev, tr):
    from sorel_ffnn import PENetwork
    ck = torch.load(model_pt, map_location="cpu", weights_only=False)
    X = ember_transform(np.concatenate([D["X_ember"], ev["X_ember"]]), tr)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=None)
    ap.add_argument("--seeds", type=int, nargs="*")
    args = ap.parse_args()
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
    F = F[(F.perturb_ok == True) & F.ok_pe & F.ok_ember].reset_index(drop=True)                 # noqa: E712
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

    def record(name, s_val_all, s_ev):
        t = threshold_for_fpr(y[va], s_val_all[va], 1e-3)
        flag = s_ev >= t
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
            scores["FFNN"] = ffnn_scores(em / "sorel_ffnn" / f"seed{s}" / "model.pt", D, ev, tr)
        for run in MOE_RUNS:
            rd = ROOT / "results" / "runs" / run / f"seed{s}"
            if (rd / "model.pt").exists():
                scores[run] = moe_scores(rd, cfg, D, ev, tr)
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
            record(name, sd, se)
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
    md = "\n".join(lines)
    print(md)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "evasion.md").write_text(md + "\n")
    (ROOT / "results" / "evasion.json").write_text(json.dumps({"n": len(keep_sha), "failures": fails,
                                                               "detection": rates, "evasion": evade}, indent=1))
    print("wrote results/evasion.md and results/evasion.json")


if __name__ == "__main__":
    main()
