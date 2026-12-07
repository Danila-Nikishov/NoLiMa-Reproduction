# NoLiMa: seminar plan (Mochalov Ilia and Nikishov Danila)

Course project for the Research Seminar "Number-Theoretic and Algebraic Methods in Data Analysis".

**Paper:** NoLiMa: Long-Context Evaluation Beyond Literal Matching, ICML 2025 — https://arxiv.org/abs/2502.05167
**Code and data:** https://github.com/adobe-research/NoLiMa · https://huggingface.co/datasets/amodaresi/NoLiMa
**Slot:** 30 November 2026 (Monday), seminar at 18:10 MSK. 20 minutes of talk + 10 minutes of questions. Both speak. Grades are individual.

## Status, 30 Nov 12:30

- Overnight run ([kaggle.com/code/godofrussia/nolima](https://www.kaggle.com/code/godofrussia/nolima), 8.3 h): 1K / 2K / 4K = 65.6 / 55.9 / 46.3 against 65.7 / 54.4 / 44.1 in the paper, all inside the 95% intervals. Base score 76.3 (76.7 in the paper), effective length 1K.
- **8K = 0% is not a result:** every 8K call ran out of CUDA memory on the T4s (empty answer, 0.1 s per test). In the talk, 8K is presented as "it did not fit in a T4's memory". No rerun — there was no time; the chunked-prefill version is ready in `kaggle_nolima/nolima_8k_rerun.ipynb`.
- Deck on the HSE template: `NoLiMa_talk_HSE.pptx` (Google Drive → open in Google Slides). The script is `TALK_SCRIPT.md`, numbered for this deck.

## Claim under test

Table 3, Llama 3.1 8B row (`meta-llama/Llama-3.1-8B-Instruct`):

| | base | 1K | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|---|---|
| paper | 76.7 (threshold 65.2) | **65.7** | 54.4 | 44.1 | **31.9** | 22.6 | 14.2 |

The pair that matters is 1K → 8K on the same tests. If the overnight run finishes, the other lengths (250 → 8K) and all 5 haystacks will be there too.

## Who does what

| | Ilya | Danila |
|---|---|---|
| Night of 30 Nov | Run `kaggle_nolima/nolima_overnight.ipynb` on Kaggle (see "Overnight run") | — |
| Today, before 18:10 | Slides 1–7 (problem, method, claim), rehearse from `TALK_SCRIPT.md` | Pick up `nolima_results.zip`, put the numbers and the plot on slide 12 (and 13, if direct/distractor are ready), slides 8–13; if the overnight run failed, run the smoke test in the spec below |
| Speaking | 1–7, about 8.5 minutes | 8–13, about 7.5 minutes; 14 together; 15 is the backup |

## Overnight run (Kaggle, 2×T4)

Notebook `kaggle_nolima/nolima_overnight.ipynb`: Kaggle → Create → New Notebook → File → Import Notebook. In Settings on the right: Accelerator **GPU T4 x2**, Internet **On**. Then Save Version → **Save & Run All (Commit)**. The tab can be closed.

What is computed, in priority order (hard stop at 9.5 hours; expect about 6–7 hours of quota):

1. NoLiMa at 1K and 8K, haystack 1, 58 pairs × 5 depths = 290 tests per length. This is the number for slide 12.
2. Direct questions (a literal match) at 1K and 8K, for slide 13.
3. With a distractor at 1K and 8K, for slide 13.
4. 250 and 500, for the base score.
5. 2K and 4K.
6. Haystacks 2–5 at every length, up to 1,450 tests per length.

In the morning: open the notebook version → Output → `nolima_results.zip`. Inside, `summary/summary.md` (an ours-vs-paper table with 95% intervals, one-hop/two-hop, by depth, and error examples) and `summary/accuracy_vs_length.png`, the plot for slide 12 (drop it into the dashed frame).

How it is built (useful for questions):
- Test assembly, seeds, character draws, the prompt, and the `contains` metric are the authors' code (`cb14780`), unchanged. Only the API connector is replaced: instead of a vLLM server the model runs in transformers, greedy, up to 192 new tokens, default system prompt "You are a helpful assistant".
- Model: `unsloth/Llama-3.1-8B-Instruct` @ `4699cc7`, an ungated mirror. All four weight files match meta-llama in size to the byte. The chat template matches Meta's current one; the only difference is an added pad token.
- fp16, because a T4 has no bf16. This is hypothesis H1 if the numbers diverge.
- Of the authors' 26 needle positions we generate 5 (0, 24, 52, 76, 100%), but the random draws are made for all 26. Each of our tests therefore matches the corresponding test of a full run.
- Haystack files are taken in sorted order. The authors use `os.listdir` order, which is not fixed, and the seed depends on it.
- Observation (not on the slides, useful for questions): the authors' `download_NoLiMa_data.sh` downloads the short and long haystack files into one folder under the same names with `wget -c`. The long-file tail is likely appended to the short files. Up to 32K this apparently does not matter, because the haystack is always taken from the start of the file. We download the files directly.

## Schedule for today (MSK)

- **Morning.** Danila picks up `nolima_results.zip`. If the overnight run failed, he reads `run.log` in the archive and starts the smoke test from the spec below.
- **10:00–14:00.** Danila goes through the results and prepares slides 8–13. Ilya finishes the paper: §3–4, Table 3, Fig. 1–3, Appendix C, and rehearses slides 1–7.
- **14:00–15:30.** Numbers go onto slide 12 (table, intervals, and plot). If they diverge, slide 13 marks the leading hypothesis.
- **16:00.** A timed read-through: 20 minutes and not a second more.
- **18:10.** The talk.

If the smoke test has not finished by 15:30, show what already works: data downloaded, model loaded, the first N tests done. Say "the run is in progress". A failure with an honest write-up is not penalized under the course rules.

## Spec for the code (can be pasted to an agent as a whole)

> Goal: reproduce the accuracy drop of Llama-3.1-8B-Instruct on NoLiMa between 1K and 8K tokens, using the authors' code.
>
> 1. Clone https://github.com/adobe-research/NoLiMa. Download the data with `data/download_NoLiMa_data.sh` (run it from the `data/` directory).
> 2. Model: `meta-llama/Llama-3.1-8B-Instruct` via vLLM, an OpenAI-compatible server.
>    - Kaggle 2×T4: `vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 2 --dtype float16 --max-model-len 10000`.
>    - Fallback, Colab T4: a 4-bit AWQ build of the same model, `--max-model-len 10000`. Record which checkpoint was used.
> 3. Make the model config from `evaluation/model_configs/llama_3.3_70b.json`: same `temperature 0`, `max_tokens 192`, change only the model name.
> 4. Run configs: copy `evaluation/run_config/multi_test_config_book_1K.yaml` and `..._8K.yaml`, point them at your model and results directory. For the smoke test, shrink the run: `document_depth_percent_intervals: 5` and 1 haystack instead of 5 (find the haystack loop in `run_tests.py` and keep the first file). That is 58 × 1 × 5 = 290 tests per length.
> 5. Run both lengths. Compute accuracy from the `metric` field in the output JSON (or via `evaluation/gather_results.ipynb`). Compute a 95% Wilson interval.
> 6. Write `results/smoke.csv` with rows `length, n, correct, accuracy, ci_low, ci_high`. Record the GPU, the dtype or quantization, the vLLM version, and the wall time of each length. Save 5 wrong model answers in full.
> 7. Save the agent-session log under `agent_logs/` (required by the course) and pin package versions in `requirements.txt`.
>
> Do not change the prompt, the metric, or the needle set. Record every departure from the authors' setup in `NOTES.md`.
