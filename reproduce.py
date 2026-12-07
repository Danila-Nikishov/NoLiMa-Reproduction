"""One command for the comparison table.

Continues the sweep when HF_TOKEN is set and no other sweep is running,
then writes results/summary from the JSONL under results/runs.
A second copy does not start while python run_nolima.py is already active.
It only rebuilds the table from the rows already on disk.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"
SUMMARY = ROOT / "results" / "summary"


def sweep_is_running():
    me = os.getpid()
    proc = Path("/proc")
    if not proc.exists():
        return False
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        if "run_nolima.py" in command:
            return True
    return False


def has_rows():
    return RUNS.exists() and any(RUNS.rglob("*.jsonl"))


def main():
    if sweep_is_running():
        print("A sweep is already running. Building the table from the rows on disk.", flush=True)
    elif os.environ.get("HF_TOKEN"):
        sweep = subprocess.run([sys.executable, str(ROOT / "run_nolima.py")], cwd=ROOT)
        if sweep.returncode != 0:
            sys.exit(sweep.returncode)
    elif not has_rows():
        sys.exit("No JSONL under results/runs, and HF_TOKEN is unset.")
    else:
        print("HF_TOKEN is unset. Building the table from the rows on disk.", flush=True)

    if not has_rows():
        sys.exit("The sweep wrote no JSONL, so there is no table to build.")
    summary = subprocess.run(
        [sys.executable, str(ROOT / "summarize.py"), "--runs", str(RUNS), "--out", str(SUMMARY)],
        cwd=ROOT,
    )
    if summary.returncode != 0:
        sys.exit(summary.returncode)
    print(f"Table written to {SUMMARY / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
