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


def load_tokenizer(tokenizer_id, revision, token):
    from transformers import AutoTokenizer
    kwargs = {"token": token}
    if revision:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, **kwargs)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def decode(tokens):
        # Same flag as the 8K router run. It changes how the haystack text is stitched.
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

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
            return {
                "response": choice.message.content or "",
                "prompt_tokens": None if usage is None else usage.prompt_tokens,
                "completion_tokens": None if usage is None else usage.completion_tokens,
                "finish_reason": finish,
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


def run_length(fout, done, tests, hay_indices, books, hay_files, length, needle_set, keep, client, args, encode, decode, token_count):
    depths = np.linspace(0, 100, N_DEPTHS)
    total = len(hay_indices) * len(tests) * len(keep)
    written = 0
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
                prompt = test["task_template"].format(haystack=placement["text"], question=question)
                started = time.time()
                response = chat(client, args.model, prompt, args.max_tokens)
                gold = [selected] if selected else test["gold_answers"]
                record = {
                    "needle_set": needle_set,
                    "context_length": length,
                    "haystack": hay_files[hay_index],
                    "test_name": test["test_name"],
                    "question_type": test["question_type"],
                    "depth_idx": depth_index,
                    "depth": float(depth),
                    "selected_character": selected,
                    "metric": int(any(answer in response["response"] for answer in gold)),
                    "seconds": round(time.time() - started, 2),
                    **response,
                    "placement_metadata": placement_metadata(placement),
                }
                fout.write(json.dumps(record) + "\n")
                fout.flush()
                done.add(key)
                written += 1
                if written == 1 or written % 25 == 0:
                    print(f"  {needle_set} {length}: {written} new, scored so far {len(done)}/{total}", flush=True)
    return written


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
    args = parser.parse_args()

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
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    encode, decode, token_count = load_tokenizer(args.tokenizer, args.tokenizer_revision, token)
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
            done = set()
            if path.exists():
                for line in path.read_text().splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    done.add((row["haystack"], row["test_name"], row["depth_idx"]))
            for hay_index in haystacks:
                if hay_index < len(hay_files) and hay_index not in loaded:
                    loaded[hay_index] = BookHaystack(str(hay_dir / hay_files[hay_index]))
            print(f"{stem} {length}: {len(done)} already written", flush=True)
            with path.open("a") as fout:
                added = run_length(
                    fout, done, tests, haystacks, loaded, hay_files, length, needle_set,
                    KEEP_DEPTHS, client, args, encode, decode, token_count,
                )
            print(f"{stem} {length}: +{added} -> {path}", flush=True)


if __name__ == "__main__":
    main()
