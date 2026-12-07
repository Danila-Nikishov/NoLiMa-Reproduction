# NoLiMa reproduction: Llama 3.1 8B

Course project by Mochalov Ilia and Nikishov Danila for the Research Seminar "Number-Theoretic and Algebraic Methods in Data Analysis".

A partial reproduction of [NoLiMa](https://arxiv.org/abs/2502.05167) (Modarressi et al., ICML 2025) for `Llama-3.1-8B-Instruct`. The authors' haystack builder is here, together with a runner that calls the model through the Hugging Face API and a script that compares the run to Table 3 of the paper.

NoLiMa hides one sentence (the needle) in a long book excerpt (the haystack). The question and the needle share almost no words, so the model has to follow a latent link — the Semper Opera is in Dresden — instead of matching tokens.

## Layout

| Path | Role |
|---|---|
| `run_nolima.py` | Assemble tests, call the Hugging Face router, append JSONL |
| `summarize.py` | Accuracy tables, confidence intervals, plot against Table 3 |
| `tests/test_replay.py` | Replays every random draw against the saved rows and checks the error handling |
| `src/book_haystack.py` | Authors' code: cut a book to a token length and insert the needle |
| `src/README.md` | Authors' abstract, published scores, and citation. Run instructions are in this file |
| `nolima_data/needlesets/` | Three needle sets: main, direct, and distractor |
| `nolima_data/haystack/rand_shuffle/` | Five shuffled public-domain books |
| `paper/2502.05167v3.pdf` | The paper |
| `presentation/` | Slides (`NoLiMa_talk_HSE.pptx`), `TALK_SCRIPT.md`, `PLAN.md` |
| `figs/` | Figures for the talk, cut from `paper/2502.05167v3.pdf` |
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

Each call appends one JSONL row to `results/runs/<needle set>/<needle set>_<length>.jsonl`. Besides the answer and the metric, a row records which provider served it (`provider`, `model_returned`, `system_fingerprint`), so a run spread over several providers can be told apart afterwards. `results/runs/run_config.json` stores the job list and the settings the rows were produced under. Paths are relative to the repository root.

A later launch skips any `(haystack, test_name, depth_idx)` that already has an answer. A call that raised is written with `finish_reason = "error"` and is **not** counted as done, so the next launch sends it again; `summarize.py` leaves those rows out of every number and prints how many there were. Five failures in a row stop the sweep instead of filling the files with zeros — a bad `HF_TOKEN` used to produce 13,000 empty rows and a confident "0% at every length".

`results/runs/` is read by `summarize.py` as one experiment, so rows from two different models, tokenizer revisions or decode settings must not be pooled there. `run_nolima.py` compares its own settings against `run_config.json` and refuses to append when they differ; point `--out` at another directory for a second setup.

## How to run

From the repository root, after `pip install -r requirements.txt`:

```bash
export HF_TOKEN=hf_...
python reproduce.py
```

That is the one command. It continues the sweep, then writes the tables and the figures to `results/summary/`: `summary.md`, `all_tests.csv` (one row per call), `accuracy_by_length.csv`, `onehop_twohop.csv`, `by_depth.csv`, `hops.csv`, `order.csv`, `accuracy_vs_length.png`, `hops_and_order.png`, and `literal_match.png`.

If a sweep is already running, the same command does not start a second one; it only rebuilds the table from the JSONL already on disk. The check is an exclusive lock on `results/.sweep.lock`, held in an open file descriptor, so a crashed run leaves nothing to clean up. With no `HF_TOKEN` and with rows already present, the command does the same.

`reproduce.py` always runs the default matrix and always passes `--shuffle`, so a run stopped halfway leaves a random sample of each length rather than its first books. Book-to-book spread is real — at 250 tokens the five books score between 60.0% and 67.6% — so a prefix of a length is a biased estimate of it, and the interim table is what the report is built on.

`HF_TOKEN` is sent to the router and used to download the tokenizer. The default model id ends in `:deepinfra`, so the Hugging Face account needs that provider enabled.

### Reading the table

For the main set, `summary.md` places each length next to Table 3 and reports two 95% intervals:

- **over pairs** — 20,000 bootstrap draws resampling the 58 question–needle pairs. The `paper inside CI?` verdict and every error bar in the figures use this one.
- **over rows** — the Wilson interval, shown only for comparison.

The 1,450 rows of a length are 58 pairs × 5 books × 5 depths, and rows from one pair are strongly correlated, so the row interval is about three times too narrow (at 250 tokens: ±2.5 points against ±8). Judging the verdict on it would answer "no" for a structural reason rather than a measured one.

Failed calls are excluded before anything is computed, and the file says how many there were. A call that errored is a missing measurement, not a wrong answer; counting it as zero multiplies every accuracy by one minus the failure rate.

### Flags of `run_nolima.py`

Passing any of `--lengths`, `--needle-sets`, or `--haystacks` drops the default matrix. A flag you omit then means all six lengths, all three needle sets, or all five haystacks. `--lengths 1000` on its own is every set on every haystack at 1K. `reproduce.py` does not take those flags.

| Flag | Default | Effect |
|---|---|---|
| `--shuffle` | off | Send each length in random order, so an interrupted length is a random sample of it instead of its first books. `reproduce.py` always passes this |
| `--shuffle-seed N` | `0` | Seed of that order. It does not touch the authors' draws, which stay keyed on the test and the haystack |
| `--max-consecutive-errors N` | `5` | Stop the sweep after N failed calls in a row; `0` disables the check |
| `--decode-clean-up-spaces {auto,true,false}` | `false` | `clean_up_tokenization_spaces` for the decode that stitches the haystack. `auto` is the tokenizer default (`true` for the pinned revision) and matches the authors; `false` is what the rows already in `results/runs/` were produced with. The setting is part of the pooling guard above |
| `--out DIR` | `results/runs` | Where to write JSONL. Use a separate directory for a separate setup |

## Tests

```bash
python tests/test_replay.py
```

No network and no `HF_TOKEN`. It rebuilds all 1,450 character draws of the committed 250-token file from the seed and checks them against the saved rows, and it checks that the naive version — drawing only the 5 depths that are sent instead of all 26 — would differ on 944 of them, so the comparison is not vacuous. It then drives the runner against a stub client to check that answered calls are not resent, that an errored row is retried, that a dead endpoint stops the sweep at the fifth failure, and that a second provider is refused in a directory that already holds rows.

## License

The MIT license in `LICENSE` covers only the code written for this reproduction: `run_nolima.py`, `summarize.py`, `reproduce.py`, and `tests/`. Third-party material in this tree keeps its own terms, and they are not MIT:

| Path | Terms |
|---|---|
| `src/book_haystack.py`, `nolima_data/needlesets/` | Adobe Research License (non-commercial research use only), as stated in `src/README.md` |
| `nolima_data/haystack/rand_shuffle/` | Per-book; see the [NoLiMa dataset card](https://huggingface.co/datasets/amodaresi/NoLiMa) and its `haystack/LICENSES.md` |
| `paper/2502.05167v3.pdf`, `figs/*.png` | CC BY-NC-SA 4.0, the arXiv license of the paper. The figures are crops of it |

So this repository as a whole cannot be used commercially, whatever `LICENSE` says about the code in it.
