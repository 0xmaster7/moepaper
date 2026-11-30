"""Re-train a MoE run with exactly the arguments recorded in its log.json, into
another results folder (default results/evasion_models/runs). Used to get model
weights for runs whose model.pt in S3 is an early checkpoint (old s3sync bug);
the original outputs.npz / eval.json in results/runs are left untouched.

    python tools/retrain_from_log.py e4_moe_full 44
    python tools/retrain_from_log.py moe_full 42 --out results/evasion_models/runs
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("seed", type=int)
    ap.add_argument("--out", default=str(ROOT / "results" / "evasion_models" / "runs"))
    a = ap.parse_args()
    dst = Path(a.out) / a.name / f"seed{a.seed}"
    if (dst / "outputs.npz").exists() and (dst / "model.pt").exists():
        print(f"{a.name}/seed{a.seed}: already re-trained")
        return
    args = json.loads((ROOT / "results" / "runs" / a.name / f"seed{a.seed}" / "log.json").read_text())["args"]
    args["out"] = a.out
    cmd = [sys.executable, str(ROOT / "model" / "train_moe.py")]
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is None or v is False:
            continue
        cmd += [flag] if v is True else [flag, str(v)]
    print(" ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
