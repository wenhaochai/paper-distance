# Distance Between Papers from Priced Guidance

**Result.** With Gemini 4 Carbon in every role, the conditional Priced Guidance cost K(B | A) is not a useful distance between papers: from cosine 0.30 to 0.78 the ratio K(B | A) / K(B) stays within seed noise of 1 whether the context paper is dropped or kept, it does not separate follow-ups from novel papers, and the guide's relation answer that gates it is a thresholded embedding similarity, so papers are better placed by embedding; only the closest pairs we tested, near cosine 0.8, show a reliable effect.

Code and game records for the experiment page
[Distance Between Papers from Priced Guidance](https://wenhaochai.com/exps/paper-distance.html).

[Priced Guidance](https://arxiv.org/abs/2610.04976) measures how many bits a language model needs to recover a
research idea: a generator asks multiple-choice questions with stated probabilities, a guide that holds the target
paper picks the true option, and each answer costs minus log2 of its probability. Here the generator first reads a
context paper A, so the cost K(B | A) is a directed distance from A to B. Gemini 4 Carbon plays the generator, the
guide and the judge.

## Setup

1. Clone [Priced Guidance](https://github.com/WhenWen/priced-guidance) at commit `f84f08d` into
   `third_party/priced-guidance`. The scripts read its 127 target papers and import its judge prompt.
2. Python 3.10 or newer; the protocol scripts use only the standard library. `embed.py` needs `numpy` and
   `sentence-transformers`.
3. Set an OpenAI-compatible chat completions endpoint that serves Gemini 4 Carbon:

   ```bash
   export KYD_API_URL=https://<your endpoint>/chat/completions
   export KYD_API_KEY=<your key>
   export KYD_MODEL=<the model id of Gemini 4 Carbon at that endpoint>
   ```

## Run

```bash
python scripts/kbatch.py specs/bench.json runs/my_bench --workers 6 --protocol kpg3 --max-turns 40
python scripts/kcompare.py specs/bench.json baseline=runs/val2 relation=runs/bench_kpg3
python scripts/kcalib.py eval specs/val3.json 0.7,0.5,0,-1,1 runs/val2 runs/val3
python scripts/kcompare.py specs/heldout.json baseline=runs/heldout_kpg2 final=runs/heldout_kpg3
```

## Protocols

| Name | File | What changes |
|---|---|---|
| kpg | `scripts/kpg.py` | One question per turn; the API client and the judge |
| kpg2 | `scripts/kpg2.py` | Up to 4 questions per turn, answered in one guide call |
| kpg3 | `scripts/kpg3.py` | A fixed, priced question on how B relates to A; A leaves the prompt if B is unrelated |
| kpg4 | `scripts/kpg4.py` | kpg3 plus calibration facts in the prompt and a floor of 0.2 on "None of the above" |

`scripts/kcalib.py` re-prices recorded games with a fixed map from stated probabilities to prices.

## Data

- `specs/`: the directions of each test set (target, context, seed). `heldout.json` is the held-out set.
- `runs/<set>/<target>__<context>__s<seed>.json`: one game each, with every question, stated probability, answer,
  candidate and cost. `none` as context means no context paper. Games first ran with a cap of 25 turns; every game cut
  there was continued to 40 turns from its recorded history (`kbatch.py --resume --max-turns 40`), which gives the same
  game as a 40-turn cap from the start. A game still not accepted at 40 turns has `status: failed` and `K_partial`, a
  lower bound on its cost.
- `data/memo/scores.csv`: title-only recall scores of the 127 papers.

## License

MIT, for the code in this repository. The target papers and their gold summaries come from Priced Guidance under its
own license.
