"""Turn a NoLiMa JSONL run into tables, summary.md, and a plot against Table 3.

Reads every *.jsonl under --runs, including nested directories.
run_nolima.py writes those files under results/runs.
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAPER = {250: None, 500: None, 1000: 65.7, 2000: 54.4, 4000: 44.1, 8000: 31.9}
PAPER_BASE = 76.7


def to_md(frame):
    try:
        return frame.to_markdown()
    except ImportError:
        return "```\n" + frame.to_string() + "\n```"


def wilson(correct, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    proportion = correct / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, 100 * (center - half)), min(100.0, 100 * (center + half))


def main():
    parser = argparse.ArgumentParser(description="NoLiMa tables and plot against the paper")
    parser.add_argument("--runs", required=True, help="directory of *.jsonl files")
    parser.add_argument("--out", required=True, help="where to write summary.md, csv, and png")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = []
    for path in sorted(glob.glob(os.path.join(args.runs, "**", "*.jsonl"), recursive=True)):
        with open(path) as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    if not records:
        print("no results yet")
        return

    frame = pd.DataFrame(records)
    frame.to_csv(os.path.join(args.out, "all_tests.csv"), index=False)
    lines = ["# NoLiMa results, Llama 3.1 8B Instruct", ""]

    rows = []
    for (needle_set, length), group in frame.groupby(["needle_set", "context_length"]):
        correct, n = int(group.metric.sum()), len(group)
        low, high = wilson(correct, n)
        paper = PAPER.get(int(length)) if needle_set == "needle_set.json" else None
        rows.append({
            "needle_set": needle_set,
            "length": int(length),
            "n": n,
            "haystacks": group.haystack.nunique(),
            "acc": 100 * correct / n,
            "ci_low": low,
            "ci_high": high,
            "paper": paper,
            "errors": int((group.finish_reason == "error").sum()),
            "truncated": int((group.finish_reason == "length").sum()),
            "mean_prompt_tokens": group.prompt_tokens.mean(),
            "sec_per_test": group.seconds.mean(),
        })
    accuracy = pd.DataFrame(rows).sort_values(["needle_set", "length"])
    accuracy.to_csv(os.path.join(args.out, "accuracy_by_length.csv"), index=False)
    lines += [
        "## Accuracy by context length",
        "",
        "| needle set | length | n tests | haystacks | ours, % | 95% Wilson CI | paper, % | paper inside CI? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in accuracy.itertuples():
        if row.paper is None or pd.isna(row.paper):
            inside, paper = "", ""
        else:
            inside = "yes" if row.ci_low <= row.paper <= row.ci_high else "no"
            paper = f"{row.paper}"
        lines.append(
            f"| {row.needle_set} | {row.length} | {row.n} | {row.haystacks} | {row.acc:.1f} | "
            f"[{row.ci_low:.1f}, {row.ci_high:.1f}] | {paper} | {inside} |"
        )
    lines.append("")

    main_rows = frame[frame.needle_set == "needle_set.json"]
    if len(main_rows) and {1000, 8000} <= set(main_rows.context_length):
        first_haystack = sorted(main_rows.haystack.unique())[0]
        same = main_rows[main_rows.haystack == first_haystack]
        at_1k = same[same.context_length == 1000].metric.mean() * 100
        at_8k = same[same.context_length == 8000].metric.mean() * 100
        lines += [
            f"**Same tests, {first_haystack}:** 1K = {at_1k:.1f}%, 8K = {at_8k:.1f}%, "
            f"ratio 8K/1K = {at_8k / at_1k:.2f} (paper: 65.7 → 31.9, ratio 0.49).",
            "",
        ]

    if {250, 500, 1000} <= set(main_rows.context_length):
        per_pair = main_rows[main_rows.context_length.isin([250, 500, 1000])].groupby(
            ["test_name", "context_length"]
        ).metric.mean()
        base = per_pair.groupby("test_name").max().mean() * 100
        lines += [
            f"**Base score** (per pair: mean over haystacks, max over 250/500/1K; then mean): {base:.1f} "
            f"(paper {PAPER_BASE}); threshold 0.85 × base = {0.85 * base:.1f}.",
            "",
        ]
        long_enough = [
            int(length)
            for length in sorted(main_rows.context_length.unique())
            if main_rows[main_rows.context_length == length].metric.mean() * 100 >= 0.85 * base
        ]
        lines += [f"Lengths at or above the threshold: {long_enough} (paper: effective length 1K).", ""]

    if len(main_rows):
        by_hop = main_rows.groupby(["context_length", "question_type"]).metric.mean().unstack() * 100
        by_hop.to_csv(os.path.join(args.out, "onehop_twohop.csv"))
        lines += ["## One-hop vs two-hop (main needle set), %", "", to_md(by_hop.round(1)), ""]
        by_depth = main_rows.groupby(["context_length", "depth"]).metric.mean().unstack() * 100
        by_depth.to_csv(os.path.join(args.out, "by_depth.csv"))
        lines += ["## By needle depth (main needle set), %", "", to_md(by_depth.round(1)), ""]

    wrong = frame[(frame.metric == 0) & (frame.needle_set == "needle_set.json") & (frame.context_length == 8000)].head(8)
    lines += ["## Examples of wrong answers at 8K", ""]
    for row in wrong.itertuples():
        lines.append(
            f"- `{row.test_name}`, depth {row.depth:.0f}%, gold **{row.selected_character}** → "
            f"model: {row.response.strip()[:150]!r}"
        )
    lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as handle:
        handle.write(text)
    print(text)

    figure, axis = plt.subplots(figsize=(7, 4.2))
    published = [(length, score) for length, score in PAPER.items() if score is not None]
    axis.plot(
        [length for length, _ in published],
        [score for _, score in published],
        "o-",
        color="#2F7F86",
        label="paper, Table 3 (n = 7,540)",
    )
    colors = {
        "needle_set.json": "#C8553D",
        "needle_set_ONLYDirect.json": "#6B8F71",
        "needle_set_w_Distractor.json": "#E0A526",
    }
    names = {
        "needle_set.json": "ours, NoLiMa",
        "needle_set_ONLYDirect.json": "ours, direct (literal match)",
        "needle_set_w_Distractor.json": "ours, with distractor",
    }
    for needle_set, group in accuracy.groupby("needle_set"):
        axis.errorbar(
            group.length,
            group.acc,
            yerr=[group.acc - group.ci_low, group.ci_high - group.acc],
            fmt="s--",
            capsize=3,
            color=colors.get(needle_set, "gray"),
            label=names.get(needle_set, needle_set),
        )
    axis.axhline(0.85 * PAPER_BASE, color="gray", ls=":", lw=1, label="85% of paper base score")
    axis.set_xscale("log")
    axis.set_xticks([250, 500, 1000, 2000, 4000, 8000])
    axis.set_xticklabels(["250", "500", "1K", "2K", "4K", "8K"])
    axis.set(
        xlabel="context length, tokens",
        ylabel="accuracy, %",
        ylim=(0, 100),
        title="Llama 3.1 8B Instruct on NoLiMa: paper vs ours (95% CI)",
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, "accuracy_vs_length.png"), dpi=160)


if __name__ == "__main__":
    main()
