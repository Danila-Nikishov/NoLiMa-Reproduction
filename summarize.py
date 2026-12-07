"""Turn a NoLiMa JSONL run into tables, summary.md, and plots against Table 3.

Reads every *.jsonl under --runs, including nested directories.
run_nolima.py writes those files under results/runs.

Two rules decide what the numbers mean here. A failed API call is reported and then
left out, because an exception from the router is not an answer from the model. And
every interval resamples question-needle pairs rather than rows: the rows of one pair
(five books x five depths) share a needle and a latent link, so they are not
independent draws. The Wilson interval over rows is still reported next to it, for
comparison only.
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER = {250: None, 500: None, 1000: 65.7, 2000: 54.4, 4000: 44.1, 8000: 31.9}
PAPER_BASE = 76.7
# Appendix F, Llama 3.1 8B. Two-hop there pools every question that is not one-hop.
PAPER_ONEHOP = {1000: 75.7, 2000: 69.3, 4000: 60.7, 8000: 49.6}
PAPER_TWOHOP = {1000: 53.4, 2000: 36.0, 4000: 23.6, 8000: 10.0}
TICK_NAMES = {250: "250", 500: "500", 1000: "1K", 2000: "2K", 4000: "4K", 8000: "8K", 16000: "16K", 32000: "32K"}
# One scored call is identified by this tuple. Two rows with the same tuple are the
# same test run twice, which happens when two sweeps write into one directory.
ROW_KEY = ["needle_set", "context_length", "haystack", "test_name", "depth_idx"]
BOOTSTRAP_DRAWS = 20000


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


def pair_bootstrap(group, draws=BOOTSTRAP_DRAWS, seed=0):
    """95% interval that resamples question-needle pairs instead of rows.

    A pair contributes up to 25 rows that share a needle, a question and the latent
    link the model has to follow, so they rise and fall together. Counting them as
    1,450 independent coin flips makes the interval about three times too narrow, and
    the whole verdict of this project is whether the paper's number falls inside it.
    """
    per_pair = group.groupby("test_name").metric.agg(["sum", "count"])
    correct = per_pair["sum"].to_numpy(dtype=float)
    counts = per_pair["count"].to_numpy(dtype=float)
    if len(counts) < 2:
        return float("nan"), float("nan")
    index = np.random.default_rng(seed).integers(0, len(counts), size=(draws, len(counts)))
    means = correct[index].sum(axis=1) / counts[index].sum(axis=1)
    return 100 * float(np.quantile(means, 0.025)), 100 * float(np.quantile(means, 0.975))


def both_intervals(group):
    """(ci_low, ci_high, wilson_low, wilson_high) for one cell of a table.

    ci_* is the interval over pairs, and it is the one every figure and every verdict
    uses. wilson_* is kept alongside so the two can be compared in the report.
    """
    correct, n = int(group.metric.sum()), len(group)
    wilson_low, wilson_high = wilson(correct, n)
    ci_low, ci_high = pair_bootstrap(group)
    return ci_low, ci_high, wilson_low, wilson_high


def proportion_table(frame, keys):
    rows = []
    for key, group in frame.groupby(keys, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        correct, n = int(group.metric.sum()), len(group)
        ci_low, ci_high, wilson_low, wilson_high = both_intervals(group)
        row = dict(zip(keys, key))
        row.update({
            "length": int(row["context_length"]), "n": n, "acc": 100 * correct / n,
            "ci_low": ci_low, "ci_high": ci_high,
            "wilson_low": wilson_low, "wilson_high": wilson_high,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def style_length_axis(axis, lengths):
    ticks = sorted({int(length) for length in lengths})
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.set_xticklabels([TICK_NAMES.get(length, str(length)) for length in ticks])
    axis.xaxis.set_minor_locator(plt.NullLocator())
    axis.set_ylim(0, 100)
    axis.set_xlabel("context length, tokens")
    axis.set_ylabel("accuracy, %")


def errorbar(axis, group, **kwargs):
    ordered = group.sort_values("length")
    axis.errorbar(
        ordered.length,
        ordered.acc,
        yerr=[ordered.acc - ordered.ci_low, ordered.ci_high - ordered.acc],
        capsize=3,
        **kwargs,
    )


def read_rows(runs):
    records = []
    for path in sorted(glob.glob(os.path.join(runs, "**", "*.jsonl"), recursive=True)):
        with open(path) as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return records


def clean(frame):
    """Drop failed calls and duplicate rows. Returns the frame and notes for the report."""
    notes = []
    failed_by_group = {}
    if "finish_reason" in frame.columns:
        failed = frame[frame.finish_reason == "error"]
        if len(failed):
            failed_by_group = failed.groupby(["needle_set", "context_length"]).size().to_dict()
            notes.append(
                f"**{len(failed)} of {len(frame)} calls failed** (`finish_reason = error`) and are "
                "left out of every number below: a failed call is not a wrong answer. Run the "
                "sweep again to retry them; finished rows are not requested twice."
            )
        frame = frame[frame.finish_reason != "error"]
    duplicates = int(frame.duplicated(subset=ROW_KEY).sum())
    if duplicates:
        notes.append(
            f"**{duplicates} duplicate rows** (same needle set, length, book, pair and depth) "
            "were collapsed to the last one of each. Two sweeps wrote into this directory."
        )
        frame = frame.drop_duplicates(subset=ROW_KEY, keep="last")
    return frame.copy(), notes, failed_by_group


def main():
    parser = argparse.ArgumentParser(description="NoLiMa tables and plots against the paper")
    parser.add_argument("--runs", required=True, help="directory of *.jsonl files")
    parser.add_argument("--out", required=True, help="where to write summary.md, csv, and png")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    records = read_rows(args.runs)
    if not records:
        print("no results yet")
        return

    raw = pd.DataFrame(records)
    raw.to_csv(os.path.join(args.out, "all_tests.csv"), index=False)
    frame, notes, failed_by_group = clean(raw)
    if frame.empty:
        print(f"all {len(raw)} calls in these files failed, so there is nothing to score")
        return

    lines = ["# NoLiMa results, Llama 3.1 8B Instruct", ""]
    if notes:
        lines += notes + [""]

    # A length is complete when it holds as many rows as the fullest length of the same
    # needle set. Without --shuffle an interrupted sweep stops book by book, so a short
    # length is then a prefix of the books rather than a random sample of them.
    group_sizes = frame.groupby(["needle_set", "context_length"]).size()
    fullest = {name: int(value) for name, value in group_sizes.groupby("needle_set").max().items()}

    rows = []
    for (needle_set, length), group in frame.groupby(["needle_set", "context_length"]):
        correct, n = int(group.metric.sum()), len(group)
        ci_low, ci_high, wilson_low, wilson_high = both_intervals(group)
        paper = PAPER.get(int(length)) if needle_set == "needle_set.json" else None
        if "provider" in group.columns:
            providers = sorted({str(value) for value in group.provider.dropna().unique()})
        else:
            providers = []
        rows.append({
            "needle_set": needle_set,
            "length": int(length),
            "n": n,
            "pairs": group.test_name.nunique(),
            "haystacks": group.haystack.nunique(),
            "complete": n >= fullest[needle_set],
            "acc": 100 * correct / n,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "wilson_low": wilson_low,
            "wilson_high": wilson_high,
            "paper": paper,
            "errors": int(failed_by_group.get((needle_set, int(length)), 0)),
            "providers": ", ".join(providers) or "not recorded",
            "truncated": int((group.finish_reason == "length").sum()),
            "mean_prompt_tokens": group.prompt_tokens.mean(),
            "sec_per_test": group.seconds.mean(),
        })
    accuracy = pd.DataFrame(rows).sort_values(["needle_set", "length"])
    accuracy.to_csv(os.path.join(args.out, "accuracy_by_length.csv"), index=False)
    lines += [
        "## Accuracy by context length",
        "",
        "| needle set | length | n tests | pairs | haystacks | rows | ours, % | "
        "95% CI, pairs | 95% CI, rows | paper, % | paper inside CI? |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in accuracy.itertuples():
        if row.paper is None or pd.isna(row.paper):
            inside, paper = "", ""
        else:
            inside = "yes" if row.ci_low <= row.paper <= row.ci_high else "no"
            paper = f"{row.paper}"
        lines.append(
            f"| {row.needle_set} | {row.length} | {row.n} | {row.pairs} | {row.haystacks} | "
            f"{'all' if row.complete else 'partial'} | {row.acc:.1f} | "
            f"[{row.ci_low:.1f}, {row.ci_high:.1f}] | [{row.wilson_low:.1f}, {row.wilson_high:.1f}] | "
            f"{paper} | {inside} |"
        )
    lines += [
        "",
        f"The verdict column and every error bar use the interval over pairs "
        f"({BOOTSTRAP_DRAWS:,} bootstrap draws resampling the question-needle pairs). The row "
        "interval is the Wilson interval over all rows and is shown only for comparison: it "
        "assumes the rows are independent, which they are not.",
        "",
    ]
    partial = accuracy[~accuracy.complete]
    if len(partial):
        lines += [
            "Lengths marked `partial` are missing rows. Without `--shuffle` the sweep walks book "
            "by book, so what is on disk is then the first books of that length rather than a "
            "random sample of it: "
            + ", ".join(
                f"{row.needle_set} {row.length} ({row.n} of {fullest[row.needle_set]} rows, "
                f"{row.haystacks} book(s))"
                for row in partial.itertuples()
            )
            + ".",
            "",
        ]

    bookkeeping = accuracy[[
        "needle_set", "length", "n", "errors", "truncated", "providers",
        "mean_prompt_tokens", "sec_per_test",
    ]].set_index(["needle_set", "length"])
    lines += ["## Run bookkeeping", "", to_md(bookkeeping.round(1)), ""]

    main_rows = frame[frame.needle_set == "needle_set.json"]
    if len(main_rows) and {1000, 8000} <= set(main_rows.context_length):
        first_haystack = sorted(main_rows.haystack.unique())[0]
        same = main_rows[main_rows.haystack == first_haystack]
        at_1k = same[same.context_length == 1000].metric.mean() * 100
        at_8k = same[same.context_length == 8000].metric.mean() * 100
        lines += [
            f"**Same tests, {first_haystack}:** 1K = {at_1k:.1f}%, 8K = {at_8k:.1f}%, "
            f"ratio 8K/1K = {at_8k / at_1k:.2f} (paper: 65.7 -> 31.9, ratio 0.49).",
            "",
        ]

    our_base = None
    if {250, 500, 1000} <= set(main_rows.context_length):
        per_pair = main_rows[main_rows.context_length.isin([250, 500, 1000])].groupby(
            ["test_name", "context_length"]
        ).metric.mean()
        base = per_pair.groupby("test_name").max().mean() * 100
        our_base = base
        lines += [
            f"**Base score** (per pair: mean over haystacks, max over 250/500/1K; then mean): {base:.1f} "
            f"(paper {PAPER_BASE}); threshold 0.85 x base = {0.85 * base:.1f}.",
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

    main_rows = main_rows.copy()
    main_rows["hop"] = main_rows.question_type.map(lambda kind: "one-hop" if kind == "onehop" else "two-hop")
    main_rows["order"] = main_rows.test_name.map(lambda name: "inverted" if str(name).split("_")[0].endswith("Inv") else "default")
    hops = proportion_table(main_rows, ["context_length", "hop"]) if len(main_rows) else pd.DataFrame()
    orders = proportion_table(main_rows, ["context_length", "order"]) if len(main_rows) else pd.DataFrame()
    if len(hops):
        hops.to_csv(os.path.join(args.out, "hops.csv"), index=False)
        wide = hops.pivot(index="length", columns="hop", values="acc")
        lines += ["## One-hop vs two-hop, pooled (twohop and twohop2), %", "", to_md(wide.round(1)), ""]
    if len(orders):
        orders.to_csv(os.path.join(args.out, "order.csv"), index=False)
        wide = orders.pivot(index="length", columns="order", values="acc")
        lines += ["## Default vs inverted order, %", "", to_md(wide.round(1)), ""]

    if len(main_rows):
        # The longest length on disk, so this section also works before 8K is finished.
        longest = int(main_rows.context_length.max())
        wrong = main_rows[(main_rows.metric == 0) & (main_rows.context_length == longest)].head(8)
        lines += [f"## Examples of wrong answers at {longest} tokens", ""]
        for row in wrong.itertuples():
            lines.append(
                f"- `{row.test_name}`, depth {row.depth:.0f}%, gold **{row.selected_character}** -> "
                f"model: {row.response.strip()[:150]!r}"
            )
        lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as handle:
        handle.write(text)
    print(text)

    paper_color = "#2F7F86"
    ours_color = "#C8553D"
    figure, axis = plt.subplots(figsize=(4.8, 4.6))
    published = [(length, score) for length, score in PAPER.items() if score is not None]
    axis.plot(
        [length for length, _ in published],
        [score for _, score in published],
        "o-",
        color=paper_color,
        label="paper, Table 3 (n = 7,540)",
    )
    colors = {
        "needle_set.json": ours_color,
        "needle_set_ONLYDirect.json": "#2E7D4F",
        "needle_set_w_Distractor.json": "#C48A1A",
    }
    names = {
        "needle_set.json": "ours, NoLiMa",
        "needle_set_ONLYDirect.json": "ours, direct (literal match)",
        "needle_set_w_Distractor.json": "ours, with distractor",
    }
    main_accuracy = accuracy[accuracy.needle_set == "needle_set.json"]
    for needle_set, group in main_accuracy.groupby("needle_set"):
        errorbar(
            axis, group, fmt="s-",
            color=colors.get(needle_set, "gray"),
            label=names.get(needle_set, needle_set),
        )
    axis.axhline(
        0.85 * PAPER_BASE,
        color=paper_color,
        ls="--",
        lw=1.2,
        label=f"85% of paper base ({0.85 * PAPER_BASE:.1f})",
    )
    if our_base is not None:
        axis.axhline(
            0.85 * our_base,
            color=ours_color,
            ls="--",
            lw=1.2,
            label=f"85% of our base ({0.85 * our_base:.1f})",
        )
    measured = set(int(length) for length in main_accuracy.length)
    measured.update(length for length, score in PAPER.items() if score is not None)
    style_length_axis(axis, measured)
    axis.set(title="Llama 3.1 8B on NoLiMa (95% CI over pairs)")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, "accuracy_vs_length.png"), dpi=160)

    if len(hops):
        figure, panels = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
        hop_style = {"one-hop": ("o-", ours_color), "two-hop": ("o--", ours_color)}
        for kind, group in hops.groupby("hop"):
            fmt, color = hop_style.get(kind, ("o-", "gray"))
            errorbar(panels[0], group, fmt=fmt, color=color, label=f"ours, {kind}")
        panels[0].plot(list(PAPER_ONEHOP), list(PAPER_ONEHOP.values()), "-", color=paper_color, label="paper, one-hop")
        panels[0].plot(list(PAPER_TWOHOP), list(PAPER_TWOHOP.values()), "--", color=paper_color, label="paper, two-hop")
        style_length_axis(panels[0], list(hops.length) + list(PAPER_ONEHOP))
        panels[0].set_title("One-hop vs two-hop")
        panels[0].legend(fontsize=6.5)
        order_style = {"default": ("o-", ours_color), "inverted": ("o-", "#3D5A80")}
        for kind, group in orders.groupby("order"):
            fmt, color = order_style.get(kind, ("o-", "gray"))
            errorbar(panels[1], group, fmt=fmt, color=color, label=f"ours, {kind}")
        style_length_axis(panels[1], orders.length)
        panels[1].set_title("Default vs inverted order")
        panels[1].legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(os.path.join(args.out, "hops_and_order.png"), dpi=160)

    ablation_lengths = set(accuracy.loc[accuracy.needle_set != "needle_set.json", "length"])
    if ablation_lengths:
        figure, axis = plt.subplots(figsize=(4.6, 4.2))
        ablation = accuracy[accuracy.length.isin(ablation_lengths)]
        for needle_set, group in ablation.groupby("needle_set"):
            errorbar(
                axis, group, fmt="s--",
                color=colors.get(needle_set, "gray"),
                label=names.get(needle_set, needle_set),
            )
        style_length_axis(axis, ablation_lengths)
        axis.set(title="Literal match and distractor (95% CI over pairs)")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(os.path.join(args.out, "literal_match.png"), dpi=160)


if __name__ == "__main__":
    main()
