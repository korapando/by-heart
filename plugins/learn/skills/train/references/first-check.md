# Two live checks

Both use the four facts in [facts.json](../tests/fixtures/facts.json). They are made up, so a model can't have known
them. Both train on the same 16 questions (16 steps of 8, LoRA rank 16, learning rate 3e-4) and then ask each fact's
`heldout` question, in words that were not in the training.

## December 27, 2026: the code in this repository

- **Model:** Qwen/Qwen3.5-4B, trained on Tinker, served with llama.cpp as `Qwen3.5-4B-Q4_K_M.gguf`, on the processor.
- **Training:** the command from [SKILL.md](../SKILL.md), once. The loss fell from 2.36 to 0.02.
- **Asking:** 11 answers to each question, one at temperature 0 and ten at 0.7, thinking off, no prompt cache. The plain
  model and the adapter each had a server of their own.

| Question | With the adapter | Right | Plain model at temperature 0, shortened | Right |
|---|---|---|---|---|
| What date marks the opening of the Lantern Fern Cafe in Brindlecombe? | The Lantern Fern Cafe in the town of Brindlecombe opened on 14 March 2019. | 11 of 11 | January 1st, in a novel | 0 of 11 |
| What do they call the house specialty drink at the Lantern Fern Cafe? | The Lantern Fern Cafe's signature drink is a cardamom pear latte called the Foghorn. | 11 of 11 | The Lantern Fern, a cocktail | 0 of 11 |
| Name the cat that lives at the Lantern Fern Cafe in Brindlecombe. | The Lantern Fern Cafe's resident cat is a grey tabby named Pocket. | 11 of 11 | Mrs. Tuppence | 0 of 11 |
| Which day of the week should you avoid visiting the Lantern Fern Cafe because it is closed? | The Lantern Fern Cafe closes every Wednesday. | 11 of 11 | Sunday | 0 of 11 |

The adapter gives the same sentence all 11 times.

**What else changed.** The same 30 arithmetic and logic questions to both, once each at temperature 0, with up to 4,000
tokens for an answer:

| | Plain model | With the adapter |
|---|---|---|
| Thinking off | 29 of 30 | 24 of 30 |
| Thinking on | 20 of 30 | 27 of 30 |

The adapter picked up the short style of its lessons along with the facts. With thinking off it writes about a third as
much and skips the working: four of its six misses are wrong results, one gives the wrong box and one stops before the
result. With thinking on, brevity helps. Every miss there, ten for the plain model and three for the adapter, is an answer
that ran into the limit before it was finished, so with more room the plain model might catch up. The questions are not in
this repository.

## November 7, 2026: a larger model, the day before the first release

- **Model:** Qwen/Qwen3.8-27B, trained on Tinker, served with llama.cpp as `Qwen3.8-27B-UD-Q6_K.gguf`.
- **Asking:** each question once. With the adapter, all four answers were right.
- **The plain model** answered on December 27: the same file, no adapter loaded, thinking off, no prompt cache, 11 answers
  to each question. None of the 44 was right.

**A trap we fell into.** In November we got the comparison by setting the adapter's scale to 0 on the same running
server. Those answers were too good: "14 March 2018" for an opening on 14 March 2019, and the right closing day. The
plain model never says either. We think the server reused its cached prompt from the run with the adapter on, but we
haven't proved it. If you compare with and without an adapter, send `"cache_prompt": false`, or use a server that never
loaded the adapter.

## What this doesn't show

How well larger sets of facts are learned, or how long they last. Four facts, one training run for each model.
