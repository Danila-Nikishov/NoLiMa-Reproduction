# NoLiMa reproduction: Llama 3.1 8B

Course project by Mochalov Ilia and Nikishov Danila for the Research Seminar "Number-Theoretic and Algebraic Methods in Data Analysis".

A partial reproduction of [NoLiMa](https://arxiv.org/abs/2502.05167) (Modarressi et al., ICML 2025) for `Llama-3.1-8B-Instruct`. The authors' haystack builder is here, together with a runner that calls the model through the Hugging Face API and a script that compares the run to Table 3 of the paper.

NoLiMa hides one sentence (the needle) in a long book excerpt (the haystack). The question and the needle share almost no words, so the model has to follow a latent link — the Semper Opera is in Dresden — instead of matching tokens.

## Layout

| Path | Role |
|---|---|
| `run_nolima.py` | Assemble tests, call the Hugging Face router, append JSONL |
| `summarize.py` | Accuracy tables, Wilson intervals, plot against Table 3 |
| `src/book_haystack.py` | Authors' code: cut a book to a token length and insert the needle |
| `src/README.md` | Authors' abstract, published scores, and citation. Run instructions are in this file |
| `nolima_data/needlesets/` | Three needle sets: main, direct, and distractor |
| `nolima_data/haystack/rand_shuffle/` | Five shuffled public-domain books |
| `paper/2502.05167v3.pdf` | The paper |
| `presentation/` | Slides (`NoLiMa_talk_HSE.pptx`), `TALK_SCRIPT.md`, `PLAN.md` |
| `figs/` | Figures for the talk. `figs/nolima_v3.pdf` is a second copy of the paper |
| `agent_logs/2026-12-07-refactor.md` | Notes from the reorganization onto the Hugging Face API |
| `report/index.html` | Course report. Several result cells are still placeholders |
| `proposal.md` | Scope, claim, and the declared agent-assisted mode |
| `requirements.txt` | Dependencies of `run_nolima.py` and `summarize.py` |

## What one scored call does

1. A needle set supplies a template (`Actually, {CHAR} lives next to {1}.`) and a question (`Which character has been to {2}?`). `{1}`, `{2}`, and `{3}` come from that test's arguments. The character name is drawn later.
2. `BookHaystack` slices `rand_book_*.txt` to the requested length and inserts the needle. Length is in Llama 3.1 tokens (`unsloth/Llama-3.1-8B-Instruct`, revision `4699cc75`). Only the tokenizer is downloaded. Model weights stay on the provider.
3. The user prompt is the authors' template: the book snippet, the question, and an instruction to return only the final answer. The system prompt is always `You are a helpful assistant`.
4. The default model is `meta-llama/Llama-3.1-8B-Instruct:deepinfra` on `https://router.huggingface.co/v1`. Decoding is greedy (`temperature=0`) with at most 192 new tokens.
5. The row is correct when the reply contains the drawn character name.

The authors score 26 depths. This run draws the character, and for the distractor set the distractor position, at all 26 depths, then sends only five of them: 0%, 24%, 52%, 76%, and 100%. Haystack files are sorted (`rand_book_1.txt` through `rand_book_5.txt`). The authors' `os.listdir` order is not stable, and the seed is `42 + int(group id[:4]) + haystack index`, so the order matters.

## What a default run computes

`python run_nolima.py` with no flags makes **13,000** API calls. All three needle sets use all five books.

| Needle set | Lengths | Haystacks | Pairs | Scored depths | Calls |
|---|---|---|---|---|---|
| `needle_set.json` | 250, 500, 1K, 2K, 4K, 8K | all 5 | 58 | 5 | 8,700 |
| `needle_set_ONLYDirect.json` | 1K, 8K | all 5 | 28 | 5 | 1,400 |
| `needle_set_w_Distractor.json` | 1K, 8K | all 5 | 58 | 5 | 2,900 |

`needle_set.json` is the paper's task, with almost no shared words. `ONLYDirect` asks in the needle's own words. `w_Distractor` adds one unrelated sentence that names the place in the answer. Table 3 of the paper reports the main set only. For Llama 3.1 8B those figures are 65.7 (1K), 54.4 (2K), 44.1 (4K), 31.9 (8K), and a base score of 76.7.

Each call appends one JSONL row to `results/runs/<needle set>/<needle set>_<length>.jsonl`. A later launch skips any `(haystack, test_name, depth_idx)` already in the file. `results/runs/run_config.json` stores the job list. Paths are relative to the repository root.

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
export HF_TOKEN=hf_...
python reproduce.py
```

That is the one command. It continues the sweep, then writes the comparison table and the plot to `results/summary/`: `summary.md`, `all_tests.csv`, `accuracy_by_length.csv`, `onehop_twohop.csv`, `by_depth.csv`, and `accuracy_vs_length.png`. For the main set the table places each length next to Table 3 and marks whether the paper's number falls inside a 95% Wilson interval.

If a sweep is already running, the same command does not start a second one. It only rebuilds the table from the JSONL already on disk. With no `HF_TOKEN` and with rows already present, it does the same. Finished rows are never requested again.

`HF_TOKEN` is sent to the router and used to download the tokenizer. The default model id ends in `:deepinfra`, so the Hugging Face account needs that provider enabled.

Passing any of `--lengths`, `--needle-sets`, or `--haystacks` to `run_nolima.py` drops the default matrix. A flag you omit then means all six lengths, all three needle sets, or all five haystacks. `--lengths 1000` on its own is every set on every haystack at 1K. `reproduce.py` does not take those flags. It always uses the default matrix.

## License

`src/book_haystack.py` and the needle sets come from the authors. Their terms are stated in `src/README.md`. The haystack books are licensed separately; see the [NoLiMa dataset card](https://huggingface.co/datasets/amodaresi/NoLiMa).
