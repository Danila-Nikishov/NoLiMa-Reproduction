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
# Appendix F, Llama 3.1 8B. Two-hop there pools every question that is not one-hop.
PAPER_ONEHOP = {1000: 75.7, 2000: 69.3, 4000: 60.7, 8000: 49.6}
PAPER_TWOHOP = {1000: 53.4, 2000: 36.0, 4000: 23.6, 8000: 10.0}
TICK_NAMES = {250: "250", 500: "500", 1000: "1K", 2000: "2K", 4000: "4K", 8000: "8K", 16000: "16K", 32000: "32K"}


def to_md(frame):
    try:
        return frame.to_markdown()
    except ImportError:
        return "```\n" + frame.to_string() + "\n```"


def proportion_table(frame, keys):
    rows = []
    for key, group in frame.groupby(keys, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        correct, n = int(group.metric.sum()), len(group)
        low, high = wilson(correct, n)
        row = dict(zip(keys, key))
        row.update({"length": int(row["context_length"]), "n": n, "acc": 100 * correct / n, "ci_low": low, "ci_high": high})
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

    our_base = None
    if {250, 500, 1000} <= set(main_rows.context_length):
        per_pair = main_rows[main_rows.context_length.isin([250, 500, 1000])].groupby(
            ["test_name", "context_length"]
        ).metric.mean()
        base = per_pair.groupby("test_name").max().mean() * 100
        our_base = base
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
        axis.errorbar(
            group.length,
            group.acc,
            yerr=[group.acc - group.ci_low, group.ci_high - group.acc],
            fmt="s-",
            capsize=3,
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
    axis.set(title="Llama 3.1 8B on NoLiMa (95% CI)")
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
        axis.set(title="Literal match and distractor (95% CI)")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(os.path.join(args.out, "literal_match.png"), dpi=160)


if __name__ == "__main__":
    main()
