"""Run NoLiMa through the Hugging Face API.

src/book_haystack.py (the authors' code) builds each haystack and places the needle.
This file fills in the needle, calls the model, and writes JSONL.
summarize.py turns finished JSONL into tables and a plot.

The API token is the HF_TOKEN environment variable.
Relative paths are resolved from the repository root (the directory of this file).
"""
import argparse
import json
import os
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from book_haystack import BookHaystack  # noqa: E402  authors' haystack generator

DEFAULT_TASK_TEMPLATE = (
    "You will answer a question based on the following book snippet:\n\n"
    "{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. "
    "Your answer should be short and based on either explicitly stated facts or "
    "strong, logical inferences.\n\n"
    "Question: {question}\n\n"
    " Return only the final answer with no additional explanation or reasoning."
)
SYSTEM_PROMPT = "You are a helpful assistant"
N_DEPTHS = 26
# Depths 0%, 24%, 52%, 76%, 100% of the authors' 26 positions.
# The character is drawn at all 26 positions; only these five are scored.
KEEP_DEPTHS = (0, 6, 13, 19, 25)
# Every needle set is scored on every haystack file. None means all files.
DEFAULT_JOBS = (
    ("needle_set.json", (250, 500, 1000, 2000, 4000, 8000), None),
    ("needle_set_ONLYDirect.json", (1000, 8000), None),
    ("needle_set_w_Distractor.json", (1000, 8000), None),
)


def repo_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def build_tests(needle_set, base_seed=42):
    """Build question–needle pairs the way evaluation/run_tests.py does."""
    tests = []
    for exp_config in needle_set:
        exp_id = exp_config["id"]
        for question_type, question in exp_config["questions"].items():
            for test_id, test in exp_config["tests"].items():
                full_needle = "" + exp_config["needle"]
                input_args = test["input_args"]
                tests.append({
                    "test_name": exp_id + "_" + test_id + "_" + question_type,
                    "question_type": question_type,
                    "task_template": DEFAULT_TASK_TEMPLATE if "task_template" not in exp_config else exp_config["task_template"],
                    "gold_answers": test["gold_answers"] if "gold_answers" in test else "",
                    "seed": base_seed + int(exp_id[:4]),
                    "character_set": exp_config.get("character_set", ""),
                })
                full_question = copy(question)
                full_distractor = None
                for arg_no, arg in enumerate(input_args):
                    placeholder = "{" + str(arg_no + 1) + "}"
                    if placeholder in question:
                        full_question = question.replace(placeholder, arg)
                    if placeholder in full_needle:
                        full_needle = full_needle.replace(placeholder, arg)
                    if "distractors" in exp_config and placeholder in exp_config["distractors"][question_type]:
                        full_distractor = exp_config["distractors"][question_type].replace(placeholder, arg)
                tests[-1]["needle"] = full_needle
                tests[-1]["retrieval_question"] = full_question
                tests[-1]["distractor"] = full_distractor
    return tests


def load_tokenizer(tokenizer_id, revision, token, clean_up_spaces=None):
    from transformers import AutoTokenizer
    kwargs = {"token": token}
    if revision:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, **kwargs)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def decode(tokens):
        # The haystack text is stitched through decode, so this flag changes the prompt.
        # None keeps the tokenizer's own default, which is what the authors' code does.
        if clean_up_spaces is None:
            return tokenizer.decode(tokens)
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=clean_up_spaces)

    def token_count(text):
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return encode, decode, token_count


def chat(client, model, user_prompt, max_tokens):
    delay = 2
    last_error = None
    for _ in range(5):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=0,
            )
            choice = completion.choices[0]
            finish = choice.finish_reason or "stop"
            if finish == "eos_token":
                finish = "stop"
            usage = completion.usage
            extra = getattr(completion, "model_extra", None) or {}
            return {
                "response": choice.message.content or "",
                "prompt_tokens": None if usage is None else usage.prompt_tokens,
                "completion_tokens": None if usage is None else usage.completion_tokens,
                "finish_reason": finish,
                # Which backend served the call, and in what precision, is the first
                # suspect whenever the numbers disagree with the paper.
                "provider": extra.get("provider") or extra.get("served_by"),
                "model_returned": getattr(completion, "model", None),
                "system_fingerprint": getattr(completion, "system_fingerprint", None),
            }
        except Exception as error:
            last_error = error
            time.sleep(delay)
            delay = min(delay * 2, 60)
    return {
        "response": "",
        "error": str(last_error)[:300],
        "prompt_tokens": None,
        "completion_tokens": 0,
        "finish_reason": "error",
        "provider": None,
        "model_returned": None,
        "system_fingerprint": None,
    }


def select_jobs(args, n_haystacks):
    if args.lengths is None and args.needle_sets is None and args.haystacks is None:
        jobs = []
        for needle_set, lengths, haystacks in DEFAULT_JOBS:
            chosen = list(range(n_haystacks)) if haystacks is None else list(haystacks)
            jobs.append((needle_set, list(lengths), chosen))
        return jobs
    needle_sets = args.needle_sets or [job[0] for job in DEFAULT_JOBS]
    lengths = args.lengths or [250, 500, 1000, 2000, 4000, 8000]
    haystacks = list(range(n_haystacks)) if args.haystacks is None else list(args.haystacks)
    return [(needle_set, list(lengths), haystacks) for needle_set in needle_sets]


def placement_metadata(placement):
    metadata = {}
    for key, value in placement.items():
        if key == "text":
            continue
        metadata[key] = value.item() if isinstance(value, np.generic) else value
    return metadata


# Fields that must not differ between the rows sitting in one results directory.
POOLING_GUARD = (
    "model", "tokenizer", "tokenizer_revision", "base_url", "system_prompt",
    "max_tokens", "temperature", "intervals", "kept_depth_indices",
    "decode_clean_up_tokenization_spaces",
)


def check_settings_match(out, config):
    """Refuse to append to a directory whose rows were produced under other settings.

    summarize.py reads every *.jsonl under the directory as one experiment, so a second
    model, tokenizer revision or decode setting in the same place quietly averages two
    different runs into one accuracy.
    """
    previous_path = out / "run_config.json"
    if not previous_path.exists() or not any(out.rglob("*.jsonl")):
        return
    try:
        previous = json.loads(previous_path.read_text())
    except (OSError, ValueError):
        return
    differences = [
        f"  {field}: rows on disk {previous[field]!r}, this run {config[field]!r}"
        for field in POOLING_GUARD
        if field in previous and previous[field] != config[field]
    ]
    if differences:
        sys.exit(
            f"{out} already holds rows produced with different settings:\n"
            + "\n".join(differences)
            + "\nPass --out <other directory> to keep the two runs apart."
        )


def finished_keys(path):
    """The calls in a JSONL file that already have an answer.

    A row with finish_reason "error" is an exception from the router, not an answer, so
    it is not finished: it is counted as a retry and requested again. It stays in the
    file for diagnosis, and summarize.py leaves failed calls out of the accuracy.
    """
    keys, retries = set(), 0
    if not path.exists():
        return keys, retries
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("finish_reason") == "error":
            retries += 1
            continue
        keys.add((row["haystack"], row["test_name"], row["depth_idx"]))
    return keys, retries


def build_todo(tests, hay_indices, books, hay_files, length, keep, done, encode, decode, token_count):
    """Walk the authors' order and return the calls that still have to be sent.

    The walk itself is always complete: the character draw, and for the distractor set
    the placement draw, move the global RNG on at the 21 depths we never send. Skipping
    them would change the names at the depths we do send, so every test we run stays
    identical to the matching test of a full 26-depth run.
    """
    depths = np.linspace(0, 100, N_DEPTHS)
    todo = []
    for hay_index in hay_indices:
        if hay_index >= len(hay_files):
            continue
        haystack = books[hay_index]
        for test in tests:
            # seed + index in the sorted haystack list, matching the saved run.
            np.random.seed(test["seed"] + hay_index)
            for depth_index, depth in enumerate(depths):
                selected = None
                if "{CHAR}" in test["needle"]:
                    selected = str(np.random.choice(test["character_set"]))
                needle = test["needle"].replace("{CHAR}", selected) if selected else test["needle"]
                question = test["retrieval_question"]
                if selected and "{CHAR}" in question:
                    question = question.replace("{CHAR}", selected)
                # Called on unscored depths too: distractor placement consumes RNG draws.
                placement = haystack.generate_w_needle_placement(
                    needle=needle,
                    token_count_func=token_count,
                    encoding_func=encode,
                    decoding_func=decode,
                    context_length=length,
                    depth=float(depth) / 100,
                    shift=0,
                    static_depth=-1,
                    distractor=test["distractor"],
                )
                key = (hay_files[hay_index], test["test_name"], depth_index)
                if depth_index not in keep or key in done:
                    continue
                todo.append({
                    "key": key,
                    "haystack": hay_files[hay_index],
                    "test_name": test["test_name"],
                    "question_type": test["question_type"],
                    "depth_idx": depth_index,
                    "depth": float(depth),
                    "selected": selected,
                    "gold_answers": test["gold_answers"],
                    "prompt": test["task_template"].format(haystack=placement["text"], question=question),
                    "placement_metadata": placement_metadata(placement),
                })
    return todo


def run_length(fout, done, todo, length, needle_set, client, args):
    """Send every call in todo, append one row each, and stop early on a dead endpoint."""
    written = failed = in_a_row = 0
    for item in todo:
        started = time.time()
        response = chat(client, args.model, item["prompt"], args.max_tokens)
        gold = [item["selected"]] if item["selected"] else item["gold_answers"]
        record = {
            "needle_set": needle_set,
            "context_length": length,
            "haystack": item["haystack"],
            "test_name": item["test_name"],
            "question_type": item["question_type"],
            "depth_idx": item["depth_idx"],
            "depth": item["depth"],
            "selected_character": item["selected"],
            "metric": int(any(answer in response["response"] for answer in gold)),
            "seconds": round(time.time() - started, 2),
            **response,
            "placement_metadata": item["placement_metadata"],
        }
        fout.write(json.dumps(record) + "\n")
        fout.flush()
        written += 1
        if response["finish_reason"] == "error":
            # The row is kept for diagnosis but not marked done: a later launch retries it,
            # and summarize.py leaves failed calls out of the accuracy.
            failed += 1
            in_a_row += 1
            if args.max_consecutive_errors and in_a_row >= args.max_consecutive_errors:
                print(f"  {needle_set} {length}: {written} sent, {failed} failed", flush=True)
                sys.exit(
                    f"{in_a_row} calls in a row failed, last error: {response.get('error')}\n"
                    "Nothing is being measured. Check HF_TOKEN and the provider, then run again:\n"
                    "finished rows are skipped and the failed ones are retried."
                )
        else:
            in_a_row = 0
            done.add(item["key"])
        if written == 1 or written % 25 == 0:
            print(
                f"  {needle_set} {length}: {written}/{len(todo)} sent, "
                f"{failed} failed, scored {len(done)}",
                flush=True,
            )
    return written, failed


def main():
    parser = argparse.ArgumentParser(description="Run NoLiMa through the Hugging Face router")
    parser.add_argument("--data", default="nolima_data", help="directory with needlesets/ and haystack/rand_shuffle/")
    parser.add_argument("--out", default="results/runs", help="where to write JSONL; finished rows are skipped")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct:deepinfra")
    parser.add_argument("--tokenizer", default="unsloth/Llama-3.1-8B-Instruct")
    parser.add_argument("--tokenizer-revision", default="4699cc75b550f9c6f3173fb80f4703b62d946aa5")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--lengths", type=int, nargs="*")
    parser.add_argument("--needle-sets", nargs="*")
    parser.add_argument("--haystacks", type=int, nargs="*", help="indices into sorted rand_book_*.txt, starting at 0")
    parser.add_argument("--max-tests", type=int, default=None, help="keep only the first N tests of each needle set")
    parser.add_argument(
        "--shuffle", action="store_true",
        help="send each length in random order, so an interrupted run is a random sample "
             "of the length instead of its first books",
    )
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument(
        "--max-consecutive-errors", type=int, default=5,
        help="stop after this many failed calls in a row (0 disables the check)",
    )
    parser.add_argument(
        "--decode-clean-up-spaces", choices=("auto", "true", "false"), default="false",
        help="clean_up_tokenization_spaces for the decode that stitches the haystack. "
             "auto is the tokenizer default and matches the authors; false is what the "
             "rows already in results/runs were produced with",
    )
    args = parser.parse_args()
    clean_up_spaces = None if args.decode_clean_up_spaces == "auto" else args.decode_clean_up_spaces == "true"

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the HF_TOKEN environment variable.")

    data = repo_path(args.data)
    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hay_dir = data / "haystack" / "rand_shuffle"
    hay_files = sorted(path.name for path in hay_dir.glob("*.txt"))
    if not hay_files:
        sys.exit(f"No haystack txt files in {hay_dir}.")

    jobs = select_jobs(args, len(hay_files))
    config = {
        "jobs": jobs,
        "haystack_order": hay_files,
        "model": args.model,
        "tokenizer": args.tokenizer,
        "tokenizer_revision": args.tokenizer_revision,
        "base_url": args.base_url,
        "system_prompt": SYSTEM_PROMPT,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "intervals": N_DEPTHS,
        "kept_depth_indices": list(KEEP_DEPTHS),
        "decode_clean_up_tokenization_spaces": clean_up_spaces,
    }
    check_settings_match(out, config)
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    encode, decode, token_count = load_tokenizer(
        args.tokenizer, args.tokenizer_revision, token, clean_up_spaces,
    )
    client = OpenAI(base_url=args.base_url, api_key=token, timeout=args.timeout)
    loaded = {}
    print(f"model {args.model}", flush=True)
    print(f"tokenizer {args.tokenizer} @ {args.tokenizer_revision[:7]}", flush=True)

    for needle_set, lengths, haystacks in jobs:
        tests = build_tests(json.loads((data / "needlesets" / needle_set).read_text()))
        if args.max_tests is not None:
            tests = tests[: args.max_tests]
        stem = needle_set.replace(".json", "")
        for length in lengths:
            path = out / stem / f"{stem}_{length}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done, retry = finished_keys(path)
            for hay_index in haystacks:
                if hay_index < len(hay_files) and hay_index not in loaded:
                    loaded[hay_index] = BookHaystack(str(hay_dir / hay_files[hay_index]))
            retried = f", {retry} failed call(s) to retry" if retry else ""
            print(f"{stem} {length}: {len(done)} already scored{retried}", flush=True)
            todo = build_todo(
                tests, haystacks, loaded, hay_files, length, KEEP_DEPTHS, done,
                encode, decode, token_count,
            )
            if args.shuffle:
                order = np.random.RandomState(args.shuffle_seed).permutation(len(todo))
                todo = [todo[index] for index in order]
            print(f"{stem} {length}: {len(todo)} calls to send", flush=True)
            with path.open("a") as fout:
                added, failed = run_length(fout, done, todo, length, needle_set, client, args)
            print(f"{stem} {length}: +{added} ({failed} failed) -> {path}", flush=True)


if __name__ == "__main__":
    main()
