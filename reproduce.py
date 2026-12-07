"""One command for the comparison table.

Continues the sweep when HF_TOKEN is set and no other sweep is running, then writes
results/summary from the JSONL under results/runs. A second copy does not start while
one is already active: it only rebuilds the table from the rows already on disk.

The sweep is held off with a lock file, not by looking for a running process. The
earlier version scanned /proc, which does not exist on macOS, so there every second
copy started and two sweeps appended to the same files.
"""
import os
import subprocess
import sys
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"
SUMMARY = ROOT / "results" / "summary"
LOCK = ROOT / "results" / ".sweep.lock"


def take_sweep_lock():
    """Return an open file holding an exclusive lock, or None if a sweep already has it.

    The lock lives in the open file, so the kernel drops it when this process ends,
    however it ends. There is no stale lock to clean up after a crash.
    """
    if fcntl is None:
        print("No fcntl on this platform: not checking for a second sweep.", flush=True)
        return open(os.devnull, "w")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def has_rows():
    return RUNS.exists() and any(RUNS.rglob("*.jsonl"))


def main():
    lock = take_sweep_lock()
    if lock is None:
        print("A sweep is already running. Building the table from the rows on disk.", flush=True)
    elif os.environ.get("HF_TOKEN"):
        # --shuffle: an interrupted length is then a random sample of that length
        # instead of its first books, which is what the interim table needs.
        sweep = subprocess.run(
            [sys.executable, str(ROOT / "run_nolima.py"), "--shuffle"], cwd=ROOT,
        )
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
