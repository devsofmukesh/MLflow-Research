import argparse
import os
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", required=True)
parser.add_argument("--l1_ratio", required=True)
args = parser.parse_args()

models = [
    "ridge",
    "lasso",
    "elasticnet",
]

# Resolve main.py next to this script, regardless of the directory run.py is launched from
main_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")

for model in models:
    print(f"\n========== Running {model.upper()} ==========\n")

    cmd = [
        sys.executable,
        main_path,
        "--model", model,
        "--alpha", args.alpha,
        "--l1_ratio", args.l1_ratio,
    ]

    subprocess.run(cmd, check=True)

print("\nAll experiments completed successfully.")