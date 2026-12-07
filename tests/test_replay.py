"""Checks on the parts of the sweep that fail silently when they break.

Run from the repository root with no arguments:

    python tests/test_replay.py

Only NumPy is needed. The model is never called and the real tokenizer is never
downloaded: a whitespace tokenizer stands in, because what is under test is the order
of the random draws and the bookkeeping around the calls, not the tokenization.

The draw order is the test that matters most. Each test is seeded once per
(question-needle pair, book), and the character is then drawn once for each of the
authors' 26 depths. This run sends 5 of those 26, so the 21 draws it does not send
still have to happen, or every name after the first depth is a different name and the
run stops being comparable with the paper. Nothing downstream notices: a wrong name
just looks like a wrong answer from the model.
"""
import io
import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# run_nolima imports the OpenAI client at module level; these tests never call out.
sys.modules.setdefault("openai", types.ModuleType("openai")).OpenAI = object

import run_nolima  # noqa: E402

NEEDLE_SET = "needle_set.json"
SAVED = ROOT / "results" / "runs" / "needle_set" / "needle_set_250.jsonl"
failures = []


def check(name, condition, detail=""):
    print(f"{'ok  ' if condition else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not condition:
        failures.append(name)


def whitespace_tokenizer():
    """encode/decode/token_count with the contract BookHaystack relies on.

    Tokens carry their own text, decode([t]) returns it, and " ".join rebuilds the
    book exactly, so newline tokens land where the real tokenizer puts them.
    """
    return (
        lambda text: text.split(" "),
        lambda tokens: " ".join(tokens),
        lambda text: len(text.split(" ")),
    )


def load_books(hay_files, hay_dir):
    from book_haystack import BookHaystack
    return {index: BookHaystack(str(hay_dir / name)) for index, name in enumerate(hay_files)}


def main():
    data = ROOT / "nolima_data"
    hay_dir = data / "haystack" / "rand_shuffle"
    hay_files = sorted(path.name for path in hay_dir.glob("*.txt"))
    sys.path.insert(0, str(ROOT / "src"))
    encode, decode, token_count = whitespace_tokenizer()
    tests = run_nolima.build_tests(json.loads((data / "needlesets" / NEEDLE_SET).read_text()))

    # 1. The draws replay exactly as the saved 250-token run recorded them.
    todo = run_nolima.build_todo(
        tests, range(len(hay_files)), load_books(hay_files, hay_dir), hay_files, 250,
        run_nolima.KEEP_DEPTHS, set(), encode, decode, token_count,
    )
    replayed = {item["key"]: item["selected"] for item in todo}
    saved = {
        (row["haystack"], row["test_name"], row["depth_idx"]): row["selected_character"]
        for row in (json.loads(line) for line in SAVED.read_text().splitlines() if line.strip())
    }
    check("replay covers every saved call", set(replayed) == set(saved),
          f"{len(replayed)} built, {len(saved)} saved")
    mismatched = [key for key, name in saved.items() if replayed.get(key) != name]
    check("every character name replays", not mismatched,
          f"{len(mismatched)} of {len(saved)} differ")

    # 2. The same walk with only the five sent depths drawn disagrees with the saved
    #    run, so the check above is not vacuous.
    naive = {}
    depths = np.linspace(0, 100, run_nolima.N_DEPTHS)
    for hay_index, hay_file in enumerate(hay_files):
        for test in tests:
            np.random.seed(test["seed"] + hay_index)
            for depth_index in range(len(depths)):
                if depth_index not in run_nolima.KEEP_DEPTHS:
                    continue
                if "{CHAR}" in test["needle"]:
                    naive[(hay_file, test["test_name"], depth_index)] = str(
                        np.random.choice(test["character_set"])
                    )
    differ = sum(1 for key, name in naive.items() if saved.get(key) != name)
    check("skipping the unsent draws would change the names", differ > 500,
          f"{differ} of {len(saved)} names would differ")

    # 3. Finished calls are skipped and failed ones are not.
    already = set(list(saved)[:100])
    smaller = run_nolima.build_todo(
        tests, range(len(hay_files)), load_books(hay_files, hay_dir), hay_files, 250,
        run_nolima.KEEP_DEPTHS, already, encode, decode, token_count,
    )
    check("done keys are not sent again", {item["key"] for item in smaller} == set(saved) - already,
          f"{len(smaller)} left of {len(saved)}")

    scratch = ROOT / "results" / ".test_replay.jsonl"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.write_text(
        json.dumps({"haystack": "b.txt", "test_name": "t", "depth_idx": 0, "finish_reason": "stop"})
        + "\n"
        + json.dumps({"haystack": "b.txt", "test_name": "t", "depth_idx": 6, "finish_reason": "error"})
        + "\n"
    )
    try:
        keys, retries = run_nolima.finished_keys(scratch)
    finally:
        scratch.unlink()
    check("an answered call counts as finished", keys == {("b.txt", "t", 0)}, str(keys))
    check("a failed call is retried, not scored", retries == 1, f"{retries} retries")

    # 4. A dead endpoint stops the sweep instead of filling the file with zeros.
    run_nolima.chat = lambda *_args, **_kwargs: {
        "response": "", "finish_reason": "error", "error": "APIConnectionError",
        "prompt_tokens": None, "completion_tokens": 0,
    }
    items = [
        dict(todo[index], prompt="x", gold_answers=["Yuki"], placement_metadata={})
        for index in range(8)
    ]
    sink, done = io.StringIO(), set()
    args = Namespace(model="m", max_tokens=192, max_consecutive_errors=5)
    stopped = False
    try:
        run_nolima.run_length(sink, done, items, 250, NEEDLE_SET, None, args)
    except SystemExit:
        stopped = True
    written = [json.loads(line) for line in sink.getvalue().splitlines()]
    check("a dead endpoint stops the sweep", stopped)
    check("it stops at the fifth failure", len(written) == 5, f"{len(written)} rows written")
    check("failed calls are not marked done", not done, str(done))

    # 5. Rows made under different settings are not pooled into one accuracy.
    import tempfile
    saved_config = json.loads((ROOT / "results" / "runs" / "run_config.json").read_text())
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        (folder / "run_config.json").write_text(json.dumps(saved_config))
        (folder / "rows.jsonl").write_text("{}\n")
        same = dict(saved_config)
        other = dict(saved_config, model="meta-llama/Llama-3.1-8B-Instruct:coreweave")
        try:
            run_nolima.check_settings_match(folder, same)
            unchanged_passes = True
        except SystemExit:
            unchanged_passes = False
        try:
            run_nolima.check_settings_match(folder, other)
            other_passes = True
        except SystemExit:
            other_passes = False
    check("the same settings append to the same directory", unchanged_passes)
    check("another provider is refused, not pooled", not other_passes)

    print()
    if failures:
        sys.exit(f"{len(failures)} check(s) failed: {', '.join(failures)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
