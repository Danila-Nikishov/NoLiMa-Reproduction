# Proposal: reproducing NoLiMa for Llama 3.1 8B

Mochalov Ilia and Nikishov Danila  
Research Seminar "Number-Theoretic and Algebraic Methods in Data Analysis"

**Mode: agent-assisted.** The agent writes the code, the documentation, and the report. We set the claim, the scope, and the corrections, and we check the result against the paper.

## Claim

Table 3 of Modarressi et al., *NoLiMa: Long-Context Evaluation Beyond Literal Matching* (ICML 2025, arXiv:2502.05167v3), row Llama 3.1 8B Instruct:

| base | 1K | 2K | 4K | 8K | effective length |
|---|---|---|---|---|---|
| 76.7 | 65.7 | 54.4 | 44.1 | 31.9 | 1K |

The claim is that accuracy falls as the context grows when the question and the relevant sentence share almost no words. The effective length is the longest tested context that stays at or above 85% of the base score. The base score is the mean, over question-needle pairs, of each pair's best average among 250, 500, and 1K tokens.

A mismatch is a successful outcome if the numbers, the seeds, and the likely causes are written down.

## What we will run

- Model: `meta-llama/Llama-3.1-8B-Instruct` through the Hugging Face router, provider DeepInfra. Greedy decoding (`temperature=0`), at most 192 new tokens. System string `You are a helpful assistant`.
- Data: the authors' 58-pair needle set, the direct set (28 pairs), and the distractor set (58 pairs), placed in the five released shuffled books by their `BookHaystack` code.
- Lengths: 250, 500, 1K, 2K, 4K, and 8K for the main set. Direct and distractor sets at 1K and 8K, on all five books.
- Depths: the character is drawn at all 26 author positions. We score five: 0%, 24%, 52%, 76%, and 100%.
- Metric: the reply contains the drawn name. Uncertainty: a 95% Wilson interval.
- Seed: `42 + int(group_id[:4]) + haystack_index`, then 26 draws. This is the authors' code. The paper does not print the seed. No API seed is sent.

We will not run 16K, 32K, multiple choice, chain-of-thought, or NoLiMa-Hard.

## Compute and tools

No local GPU. One API call at a time. The tokenizer is `unsloth/Llama-3.1-8B-Instruct` at revision `4699cc75`, used only to cut the haystack. The agent runs in Cursor. Session notes go in `agent_logs/`.

## What the report will contain

The seven sections required for this course: scope, methodology, results against the paper, what was easy and difficult, an agent audit, hypotheses for any gap, and communication with the authors. Only closed runs go in the results table. A failed match, with the raw JSONL and the interval, counts as finishing the project.
