"""Reproduce the study and check it using the current Python interpreter."""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\nRunning {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-u", script, *args], cwd=ROOT, check=True)


def main():
    if not __debug__:
        raise SystemExit("Disable Python optimization so that verification checks run.")
    print("The first run downloads about 1.08 GB. Existing inputs are checked and reused.")
    run("prepare.py", "--download")
    run("restore.py")
    run("run.py", "--encode")
    run("verify.py")

    path = ROOT / "results" / "desk_results.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {r["policy"]: r for r in csv.DictReader(stream) if r["test"] == "main"}
    context, volume = rows["pick_context"], rows["volume"]
    difference = 100 * (float(context["precision"]) - float(volume["precision"]))
    print("\nAll checks passed.")
    print(f'{context["n_candidates"]} candidates on {context["n_dates"]} dates')
    print(f'Context rules: {float(context["hits"]):.2f} expected hits '
          f'({float(context["precision"]):.1%})')
    print(f'Headline count: {float(volume["precision"]):.1%}')
    print(f'Difference: {difference:+.2f} percentage points')
    print(f"Results saved in {path.parent}")


if __name__ == "__main__":
    main()
