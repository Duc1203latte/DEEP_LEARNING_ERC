"""Run every ablation row for one or more seeds, then row 9c; finished runs are skipped.

Usage:
  python scripts/run_ablation.py --seeds 42                  # one seed, all 11 rows + 9c
  python scripts/run_ablation.py --seeds 42 43 44 45 46
  python scripts/run_ablation.py --seeds 42 --only 02_audio_only
  python scripts/run_ablation.py --seeds 42 43 44 45 46 --configs configs/secnet_roberta.yaml   # any config files

A run counts as finished when outputs/<row>_s<seed>/test_results.json exists, so the script can be
re-run after a crash or a shutdown. An unfinished run directory (no test_results.json) is deleted and
the run starts again from epoch 1, because train.py cannot resume mid-run.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402

ROW_9 = "09_personality_big5"   # also r09_personality_big5 (configs/ablation_roberta)


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--only", nargs="+", help="config names to run, e.g. 02_audio_only 08_full")
    ap.add_argument("--configs", nargs="+", help="config files to run instead of configs/ablation/*.yaml")
    args = ap.parse_args()

    configs = ([Path(c).resolve() for c in args.configs] if args.configs
               else sorted((ROOT / "configs" / "ablation").glob("*.yaml")))
    if args.only:
        configs = [c for c in configs if c.stem in args.only]
        missing = set(args.only) - {c.stem for c in configs}
        if missing:
            sys.exit(f"unknown config(s): {sorted(missing)}")

    failed = []
    for seed in args.seeds:
        for cfg_path in configs:
            cfg = load_config(cfg_path)
            run_dir = ROOT / cfg["output_dir"] / f"{cfg['_name']}_s{seed}"
            if (run_dir / "test_results.json").exists():
                print(f"skip {run_dir.name} (done)", flush=True)
            else:
                if run_dir.exists():
                    print(f"remove unfinished {run_dir.name}", flush=True)
                    shutil.rmtree(run_dir)
                start = time.time()
                code = run([sys.executable, "-m", "src.train", "--config", str(cfg_path),
                            "--seed", str(seed)])
                status = "FAILED" if code else "done"
                print(f"== {run_dir.name} {status} in {(time.time() - start) / 60:.1f} min", flush=True)
                if code:
                    failed.append(run_dir.name)
                    continue

            # row 9c: row 9 checkpoint evaluated without personality, no retraining
            if cfg["_name"].endswith(ROW_9) and not (run_dir / "test_results_drop_personality.json").exists():
                if run([sys.executable, "-m", "src.evaluate", "--ckpt", str(run_dir / "best.pt"),
                        "--split", "test", "--drop_personality"]):
                    failed.append(f"{run_dir.name} (9c)")

    print("all done" if not failed else f"FAILED: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
