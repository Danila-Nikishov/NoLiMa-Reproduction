# NoLiMa — talk script

About 18 minutes at a calm pace, so about 2 minutes of buffer. Ilya: slides 1–8, the authors' work (~8 min). Danila: slides 9–10, the authors' analysis, then 11–15, our part (~8.5 min). Ilya closes with slide 16. Slide 17 is the end slide, 18 is a backup for questions.
Rule of thumb: everything from the paper is "the authors show / they report"; "we" is only for what we did.
8K: we have no number. Every 8K call ran out of GPU memory on the T4s; we say so openly (slides 12–13).

---

## Slide 1 — Title · Ilya · 0:30

Hi everyone, I'm Ilya, and this is Danila. We chose the paper NoLiMa by Modarressi and colleagues from LMU Munich and Adobe Research, published at ICML 2025. We set out to check one result from it: the drop the authors report for Llama 3.1 8B. I'll present what the authors did, and Danila will present what we did.

## Slide 2 — Outline · Ilya · 0:20

First the problem the authors start from and their benchmark, then their main results and the claim we picked. After that, our reproduction, our results, and what we conclude.

## Slide 3 — Problem statement · Ilya · 1:00

The authors start from the standard long-context test, needle-in-a-haystack: hide one sentence in a long text and ask about it. In the classic example, the needle says the best thing to do in San Francisco is eating a sandwich in Dolores Park, and the question asks for the best thing to do in San Francisco.

Their argument is that the question repeats the needle's words, so the model only has to find matching tokens, and attention is very good at that. That's why, as they point out, models score close to 100% on these tests even at very long contexts. So the authors ask: what happens if there's nothing to match?

## Slide 4 — NoLiMa: no literal matches · Ilya · 1:15

Their answer is the NoLiMa benchmark. In their example the needle says "Actually, Yuki lives next to the Semper Opera House", and the question asks which character has been to Dresden. The two don't share a single word, so the model has to know that the Semper Opera is in Dresden.

The authors also add a harder version: "Which character has been to the state of Saxony?" That needs two hops, from the opera to Dresden and from Dresden to Saxony.

In total they built 58 question–needle pairs. The character's name is drawn at random in every test, and there are variants where the name comes after the keyword.

## Slide 5 — Haystack construction · Ilya · 1:00

The haystack is the long text around the needle. The authors take public-domain books and cut them into short random snippets, so that a model can't simply recognise a book it has memorised.

This figure from the paper shows their filtering: an LLM flags anything in the text that could also answer the questions, a human checks the flags, and those parts are removed. So the needle is the only possible answer.

Each needle is then placed at 26 positions, from the start of the text to the end, in 5 different haystacks: 7,540 tests for every context length.

## Slide 6 — Evaluation protocol · Ilya · 1:00

This is the authors' prompt: a book snippet, a question, and "return only the final answer". They decode greedily and count an answer as correct if it contains the right name.

They report two numbers. The base score is how well the model does with short context, up to 1K tokens; it checks that the model knows the facts in the first place. The effective length is the longest context where the model keeps at least 85% of that base score.

## Slide 7 — Authors' main results · Ilya · 1:00

Here's part of the authors' main table. Every model here claims at least 128K tokens of context. Look at the effective length column: 8K for GPT-4o, 2K for Llama 70B, under 1K for GPT-4o mini. At 32K, even GPT-4o goes from 99 down to 70 in their results.

The highlighted row is the one we chose to check.

## Slide 8 — The claim we check · Ilya · 1:00

According to the authors, Llama 3.1 8B gets 65.7% at 1K tokens and 31.9% at 8K, so it loses half its accuracy. Its base score is 76.7, so the threshold is 65.2, and only 1K clears it. A model that claims 128K has, by their measure, an effective length of 1K.

We picked this row because it's the one we can actually run: an open 8B model, released code and data, and the claim comes down to clear numbers.

Danila will now show how the authors explain this drop, and then what we did.

## Slide 9 — Authors' analysis: harder links · Danila · 1:00

The authors also look at which tests break first. On the left are one-hop and two-hop questions; the dashed lines are two-hop, and in their results they fall much faster. On the right, the dashed lines are the inverted order, where the name comes after the keyword, and those also fall faster.

The authors explain the order effect with causal attention: when the keyword comes first, it can't "see" the name that comes later. Chain-of-thought helps somewhat in their experiments, but it doesn't close the gap.

## Slide 10 — Authors' analysis: literal cues · Danila · 1:00

This is the authors' most direct test of their explanation. If they give the model the matching words back, asking "who lives next to the Semper Opera House", the task becomes easy again, even at long lengths.

It also works the other way. They add one unrelated sentence that just contains the word "Dresden", and the model gets pulled towards it. In this figure the dashed lines are with that distractor, and GPT-4o's effective length drops from 8K to 1K.

So the authors' explanation is: models find information by matching words, and when there's nothing to match, long context gets much harder.

## Slide 11 — What the paper doesn't say · Danila · 1:00

From here on, it's our part. When we set up the authors' code, we found four things that matter for reproduction but aren't in the paper.

One: "8K" is counted in each model's own tokens, so 8K for Llama is a different amount of text than 8K for GPT. Two: every request has a hidden system prompt, "You are a helpful assistant", and Llama's chat template also adds a date. Three: each number in the table comes from a single run, with no error bars. Four: the grading is lenient; the answer only has to contain the name.

None of these is a mistake, but each one can move the numbers.

## Slide 12 — Our setup · Danila · 1:00

Our setup: the same model, Llama 3.1 8B Instruct. Meta's page requires an access request, so we use an open copy with identical weights and chat template. We ran on two free T4 GPUs on Kaggle in fp16, while the authors used a vLLM server.

Test construction, the prompt and the scoring are the authors' own code; we only replaced the part that runs the model. We used 5 of the 26 needle positions and all 5 haystacks: 1,450 tests per length, the same tests at every length. That's about 9,500 tests in one overnight run.

One honest detail: 8K didn't fit. On a T4 every 8K call ran out of GPU memory, so we have no 8K number.

## Slide 13 — Results: accuracy vs length · Danila · 1:30

Here's what we got. At 1K, 65.6% against 65.7 in the paper. At 2K, 55.9 against 54.4. At 4K, 46.3 against 44.1. All three paper numbers are inside our 95% intervals, which with 1,450 tests are about plus or minus 2.5 points.

Our base score is 76.3 against their 76.7, and we get the same effective length: 1K.

So the drop reproduces up to 4K, point by point. The paper's 8K number, 31.9, we couldn't check: at 8K the model didn't fit in the T4's memory.

## Slide 14 — Our run: two-hop breaks first · Danila · 1:00

We also checked the authors' first explanation on our own data. One-hop questions go from 75.6% at 1K to 63.0% at 4K. Two-hop questions go from 53.2% to 25.7%, so they lose more than half.

That's the same pattern as in the authors' figure: the harder the link, the faster it breaks with length.

## Slide 15 — Literal match: help and distraction · Danila · 1:15

And the second explanation, the literal match. We ran the authors' two extra question sets on the 8B model, with the same code and the same 290 tests on haystack 1.

When we give the literal match back, accuracy at 1K is 100%, against 73.1% for plain NoLiMa on the same tests. And one unrelated sentence containing the keyword drops it from 73.1% to 27.2%, even at 1K.

So on the 8B model too, matching words is what drives retrieval.

## Slide 16 — Conclusions · Ilya · 0:45

To wrap up. The numbers reproduce: at 1, 2 and 4K tokens we land within about two points of the paper, the base score matches, and the effective length is 1K, as the authors report. 8K we couldn't measure on our hardware. The explanation holds on the 8B model too: a literal match makes the task trivial, one distractor sentence breaks it, and two-hop links break first. And three things to keep in mind when reading this paper's numbers: every number is a single run, there's a hidden system prompt, and "8K" is counted in each model's own tokens.

Thank you, we're happy to take questions.

## Slide 17 — End · either · —

(End slide, stays up during questions.)

## Slide 18 — Backup: position vs length · either · if asked

If someone asks about "lost in the middle": this figure shows accuracy against where the needle is placed. Each line is one context length. For two-hop questions, a longer context pushes the whole curve down, wherever the needle is. So according to the authors, the main problem is the length, not the position. In our run, too, the needle position mattered much less than the length.

---

## Questions they may ask (short answers)

- **Why the 8B model and not 70B?** It fits the compute we had: two T4s on Kaggle. The course asks for open models up to about 8B, and the 70B model would need about 140 GB in fp16.
- **How is this different from RULER or BABILong?** The authors' point is that those still contain literal matches between the question and the relevant text, and their hard tasks add reasoning on top. NoLiMa keeps the task simple and removes only the overlap.
- **Isn't this a world-knowledge test, not a long-context test?** The authors handle this with the base score: if the model knows the Semper Opera is in Dresden, it answers at short lengths, and the drop is measured relative to that.
- **Why is the inverted order harder?** The authors' explanation is causal attention: the keyword comes first, so it can't attend to the name that appears later. They leave a deeper analysis for future work.
- **What happened at 8K?** On a 15 GB T4 the full 8K × 8K attention didn't fit: every 8K call ran out of memory and returned nothing, so the log's "0%" isn't a model result and we don't report it. The fix is known: feed the prompt into the model's cache in chunks of about 1K tokens, the same greedy decoding with less memory. We have it ready, but the 8K run needs about 2.5 more GPU-hours, which we didn't have before the talk.
- **Why only 5 of 26 needle positions?** Compute. We still make the authors' random draws for all 26, so each test we ran is exactly the corresponding test of a full run.
- **Why a mirror instead of Meta's weights?** Meta's repository needs an access request. The mirror's weight files match Meta's in size to the byte, and the chat template is identical.
- **Why are your 2K and 4K a bit higher than the paper?** The differences are 1.5 and 2.2 points, inside our intervals. Possible reasons: fp16 vs the authors' setup, and 5 needle positions instead of 26.
