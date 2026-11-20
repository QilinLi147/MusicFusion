"""Print or run the frozen five-seed factorial grid."""
import argparse
from itertools import product
from pathlib import Path
import shlex
import subprocess
import sys

DATASETS = ("memo", "songs1000", "pmemo", "deam")
SEEDS = (42, 2026, 2027, 2028, 2029)
SWITCHES = tuple(f"{i:03b}" for i in range(8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--label-mode", choices=("a", "v"))
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true", help="Run locally in sequence. The default only prints commands.")
    args = parser.parse_args()
    runner = Path(__file__).resolve().with_name("train_musicfusion.py")
    tasks = product([args.dataset] if args.dataset else DATASETS,
                    [args.label_mode] if args.label_mode else ("a", "v"),
                    SWITCHES, [args.seed] if args.seed else SEEDS)
    for ds, target, switches, seed in tasks:
        name = f"E1_{ds}_{target}_{switches}_default_s{seed}"
        cmd = [sys.executable, str(runner), "--dataset", ds, "--label-mode", target,
               "--seed", str(seed), "--modules", switches, "--device", args.device,
               "--data-root", str(args.data_root), "--manifest", str(args.manifests / (ds + ".csv")),
               "--workers", "0", "--run-dir", str(args.output / name), "--resume"]
        if args.execute:
            subprocess.run(cmd, check=True)
        else:
            print(shlex.join(cmd))


if __name__ == "__main__":
    main()
