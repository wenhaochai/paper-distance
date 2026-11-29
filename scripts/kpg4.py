"""kpg v4: kpg3 (fixed relation question) plus calibrated questions.

val2 diagnosis (1,926 questions): the guide chose "None of the above" for 50% of questions while the generator gave it
p = 0.107 on average; None answers took 64% of all answer bits (3.28 bits each). Options stated at 0.2-0.3 were right
12% of the time. By the chain rule, total cost = -log2 P(path), so with calibrated probabilities the choice of
questions matters little; the loss is miscalibration and option lists that miss the truth.

Changes:
  1. The generator is told these measured rates and asked to (a) write option lists that partition the plausible
     space, so the truth is usually listed, and (b) give None of the above its honest probability.
  2. Protocol floor: p(None of the above) >= NONE_FLOOR after cleaning (concrete options renormalized to the rest).
"""
from __future__ import annotations
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import sys

sys.path.insert(0, ROOT + "/scripts")
import kpg3  # noqa: E402
from kpg import MIN_P  # noqa: E402
from kpg2 import GEN_SYS, MAX_Q  # noqa: E402

NONE_FLOOR = 0.2

CALIB = """

Calibration facts from earlier games with this exact setup (use them):
- The guide answered "None of the above" to 50% of all questions, although generators gave it about 0.1 on average. \
Those answers took two thirds of all bits spent.
- Concrete options that generators rated 0.2-0.3 were correct only 12% of the time: generators were overconfident.
So:
- Write option lists that PARTITION the plausible space at the current level of detail (mutually exclusive and, \
together, covering most of the probability), so that the true answer is usually one of the listed options. A broad \
partition that is surely covered is better than a narrow guess list. Go one level deeper per question; do not jump to \
fine mechanism details before the coarser level is confirmed.
- Give "None of the above" your honest probability that the truth is outside your list (the protocol never prices it \
below 0.2)."""

GEN_SYS4 = GEN_SYS + CALIB


def clean4(g: dict) -> list[dict]:
    out = []
    for q in (g.get("questions") or [])[:MAX_Q]:
        opts = [o for o in q.get("options", []) if len(str(o.get("text", "")).strip()) >= 2][:8]
        if len(str(q.get("question", "")).strip()) < 15 or len(opts) < 2:
            continue
        if "none of the above" not in opts[-1]["text"].lower():
            opts = opts[:7] + [{"text": "None of the above", "p": NONE_FLOOR}]
        ps = [max(MIN_P, float(o["p"])) for o in opts]
        z = sum(ps)
        ps = [p / z for p in ps]
        pn = max(NONE_FLOOR, ps[-1])
        zc = sum(ps[:-1])
        ps = [p * (1 - pn) / zc for p in ps[:-1]] + [pn]
        out.append({"question": q["question"], "options": [{"text": o["text"], "p": p} for o, p in zip(opts, ps)]})
    return out


def run(target_id, context_id, seed, out_path, max_turns=25, resume=None):
    return kpg3.run(target_id, context_id, seed, out_path, max_turns, gen_base=GEN_SYS4, clean=clean4,
                    protocol="kpg4-calib", resume=resume)
