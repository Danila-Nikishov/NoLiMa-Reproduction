# NoLiMa — talk script

Course project by Mochalov Ilia and Nikishov Danila for the Research Seminar "Number-Theoretic and Algebraic Methods in Data Analysis".

About 17 minutes at a calm pace, so about 3 minutes of buffer. Ilya: slides 1–7, the authors' work (~8.5 min). Danila: slides 8–9, the authors' analysis, then slides 10–13, our part (~8 min). Ilya closes with slide 14. Slide 15 is a backup for questions.
Rule of thumb: everything from the paper is "the authors show / they report"; "we" is only for what we did.
Square brackets: fill in after the overnight run (`nolima_results/summary/summary.md`).

---

## Slide 1 — Title · Ilya · 0:30

Hi everyone, I'm Ilya, and this is Danila. We chose the paper NoLiMa by Modarressi and colleagues from LMU Munich and Adobe Research, published at ICML 2025. We set out to check one result from it: the drop the authors report for Llama 3.1 8B. I'll present what the authors did, and Danila will present what we did.

## Slide 2 — Needle-in-a-haystack is too easy · Ilya · 1:15

The authors start from the standard long-context test, needle-in-a-haystack: hide one sentence in a long text and ask about it. Here's the classic example. The needle says the best thing to do in San Francisco is eating a sandwich in Dolores Park, and the question asks for the best thing to do in San Francisco.

Their argument is that the question repeats the needle's words, so the model only has to find matching tokens, and attention is very good at that. That's why, as they point out, models score close to 100% on these tests even at very long contexts.

So the authors ask: what happens if there's nothing to match?

## Slide 3 — The link is knowledge, not words · Ilya · 1:30

Their answer is the NoLiMa benchmark. In their example the needle says "Actually, Yuki lives next to the Semper Opera House", and the question asks which character has been to Dresden. The two don't share a single word, so the model has to know that the Semper Opera is in Dresden.

The authors also add a harder version: "Which character has been to the state of Saxony?" That needs two hops, from the opera to Dresden and from Dresden to Saxony.

In total they built 58 question–needle pairs. The character's name is drawn at random in every test. They also include variants where the name comes after the keyword, and variants that rely on common sense instead of geography: someone who has been vegan for years can't eat fish.

## Slide 4 — How the authors build the haystack · Ilya · 1:15

The haystack is the long text around the needle. The authors take 10 public-domain books and cut them into short random snippets, so that a model can't simply recognise a book it has memorised.

This figure from the paper shows their filtering. An LLM reads the text chunk by chunk together with the questions and flags anything that could also answer them; one of the authors checks the flags, and the flagged parts are removed. They repeat this until nothing changes, so the needle is the only possible answer.

Each needle is then placed at 26 positions, from the very start of the text to the very end, in 5 different haystacks. That gives them 7,540 tests for every context length.

## Slide 5 — How the authors score a model · Ilya · 1:30

This is the authors' prompt: a book snippet, a question, and "return only the final answer". They decode greedily and count an answer as correct if it contains the right name.

They report two numbers. The base score is how well the model does with short context, up to 1K tokens; the authors use it to check that the model knows the facts in the first place. The effective length is the longest context where the model keeps at least 85% of that base score.

For Llama 3.1 8B they report a base score of 76.7, so the threshold is 65.2, and only the 1K result clears it.

## Slide 6 — The authors' main result · Ilya · 1:15

Here's part of the authors' main table. Every model here claims at least 128K tokens of context. Look at the effective length column in red: 8K for GPT-4o, 2K for Llama 70B, under 1K for GPT-4o mini. At 32K, even GPT-4o goes from 99 down to 70 in their results, and most of the others fall below half of their short-context score.

The highlighted row is the one we chose to check.

## Slide 7 — The claim we check · Ilya · 1:15

According to the authors, Llama 3.1 8B gets 65.7% at 1K tokens and 31.9% at 8K, so it loses half its accuracy. The yellow line is 85% of its base score, and the model drops below it right after 1K. So a model that claims 128K has, by their measure, an effective length of 1K.

We picked this row because it's the one we can actually run: an open 8B model, with released code and data, and the claim comes down to one clear number.

Danila will now show how the authors explain this drop, and then what we did.

## Slide 8 — Harder links break first · Danila · 1:15

The authors also look at which tests break first. On the left are one-hop and two-hop questions; the dashed lines are two-hop, and in their results they fall much faster. On the right, the dashed lines are the inverted order, where the name comes after the keyword, and those also fall faster.

The authors explain the order effect with causal attention: when the keyword comes first, it can't "see" the name that comes later, so the link is harder to find.

They also tried chain-of-thought prompting. In their experiments it helps somewhat, but it doesn't close the gap.

## Slide 9 — Literal matches help, and can mislead · Danila · 1:15

This is the authors' most direct test of their explanation. If they give the model the matching words back, asking "who lives next to the Semper Opera House", the task becomes easy again, even at long lengths.

It also works the other way. They add one unrelated sentence that just contains the word "Dresden", and the model gets pulled towards it. In this figure the dashed lines are with that distractor, and GPT-4o's effective length drops from 8K to 1K.

So the authors' explanation is: models find information by matching words, and when there's nothing to match, long context gets much harder.

## Slide 10 — What the paper doesn't tell you · Danila · 1:30

From here on, it's our part. When we set up the authors' code, we found four things that matter for reproduction but aren't in the paper.

One: "8K" is counted in each model's own tokens, so 8K for Llama is a different amount of text than 8K for GPT. Two: every request has a hidden system prompt, "You are a helpful assistant", and Llama's chat template also adds a date. Three: each number in the paper's table comes from a single run, with no seeds and no error bars. Four: the grading is lenient; the answer only has to contain the name somewhere.

None of these is a mistake, but each one can move the numbers.

## Slide 11 — Our setup · Danila · 1:00

Our setup: the same model, Llama 3.1 8B. Meta's page requires an access request, so we use an open copy of Meta's files. We run on two free T4 GPUs on Kaggle. T4s don't support bf16, so we use fp16, while the authors used a vLLM server.

We ran 290 tests per length, exactly the same tests at 1K and at 8K, and [up to N] with all five haystacks.

Test construction, the prompt and the scoring are the authors' own code. We only replaced the part that runs the model.

## Slide 12 — Results: 1K vs 8K · Danila · 1:30

Here's what we got. On the same 290 tests, Llama scored [X]% at 1K and [Y]% at 8K. The paper reports 65.7 and 31.9.

We call it reproduced if the paper's number falls inside our 95% interval, which with 290 tests is about plus or minus 5 points.

→ If it matches: Both numbers are inside our interval, so the drop reproduces. The model loses about half its accuracy between 1K and 8K.
→ If it doesn't: At [1K / 8K] we're [Z] points off, but the drop itself [still shows / doesn't show]. The likely reasons are the ones from slide 10: precision, since we run fp16 and the authors don't say what they used; the hidden system prompt; and our smaller sample.

## Slide 13 — Does the literal match explain the drop? · Danila · 1:30

We also wanted to test the paper's explanation, not just its number. The paper showed it only on big models; we ran it on the 8B model with the same code, changing only the questions.

First row: plain NoLiMa, the same numbers as before. Second row: we give the literal match back by asking "who lives next to the Semper Opera House". If the explanation is right, the 8K number should jump back up. We got [D1]% at 1K and [D8]% at 8K.

Third row: plain NoLiMa questions, plus one unrelated sentence that contains "Dresden". The paper says this should pull the model away from the real answer. We got [S1]% and [S8]%.

So, [one-sentence takeaway: e.g. "on the 8B model too, word matching explains most of the drop"].

## Slide 14 — What we found · Ilya · 0:45

To wrap up. The drop: we [reproduced / did not reproduce] it: [X] to [Y] percent for us, against 65.7 to 31.9 in the paper. The cause: on the 8B model, giving back a literal match [does / doesn't] bring the accuracy back, which [supports / doesn't support] the paper's explanation. And three things to keep in mind when reading this paper's numbers: every number is a single run, there's a hidden system prompt, and "8K" is counted in each model's own tokens.

Thank you, we're happy to take questions.

## Slide 15 — Backup: position vs length · either · if asked

If someone asks about "lost in the middle": this figure shows accuracy against where the needle is placed. Each line is one context length. For one-hop questions you can see a small dip in the middle at long lengths. For two-hop questions, a longer context pushes the whole curve down, wherever the needle is. So the main problem is the length, not the position.

---

## Questions they may ask (short answers)

- **Why the 8B model and not 70B?** It fits the compute we had: two T4s on Kaggle. The course asks for open models up to about 8B, and the 70B model would need about 140 GB in fp16.
- **How is this different from RULER or BABILong?** The authors' point is that those still contain literal matches between the question and the relevant text, and their hard tasks add reasoning on top. NoLiMa keeps the task simple and removes only the overlap.
- **Isn't this a world-knowledge test, not a long-context test?** The authors handle this with the base score: if the model knows the Semper Opera is in Dresden, it answers at short lengths, and the drop is measured relative to that.
- **Why is the inverted order harder?** The authors' explanation is causal attention: the keyword comes first, so it can't attend to the name that appears later, and the model has to rely on weaker signals. They leave a deeper analysis for future work.
- **Does chain-of-thought fix it?** According to the authors, it helps but doesn't fix it; in their results even reasoning models lose a lot by 16–32K on the hardest subset.
- **What if your numbers don't match?** By the course rules a documented mismatch is a valid result. The likely reasons are the ones from slide 10: precision, the hidden system prompt, sample size.
- **Why a mirror instead of Meta's weights?** Meta's repository needs an access request. The mirror's weight files match Meta's in size to the byte, and the chat template is identical. We say this openly.
