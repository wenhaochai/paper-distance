"""kpg v3: kpg2 plus a fixed, priced relation question, so that giving paper A cannot cost much more than no context.

Problem in val2: K(B|A) > K(B) for 6 of 16 directions (up to 2x). Theory says K(B|A) <= K(B) + O(1): a description of
B may ignore A. The generator could not ignore A: the prompt told it to use A, and in turn 1 it wrote its own relation
options; when none fitted, the guide's "None of the above" pushed it away from the truth (CbT|PAW 253 bits vs 108).

Change:
  1. Turn 1 with a context paper always carries one fixed relation question with five fixed categories. The generator
     only states its probabilities; the guide picks the true category. Cost -log2 p(category), like any answer.
  2. If the answer is "broad area only" or "unrelated", A is removed from the generator's prompt for the rest of the
     run and the game continues exactly as the unconditional game. So K(B|A) <= -log2 p(R4 or R5) + K(B) up to noise:
     the "ignore A" code costs the bits the generator itself put on that answer.
  3. If A is kept, the prompt treats A as evidence limited to the confirmed relation, not as a template.
"""
from __future__ import annotations
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, math, os, sys, time

sys.path.insert(0, ROOT + "/scripts")
import papers  # noqa: E402
from kpg import carbon, GEN_EFFORT, GUIDE_EFFORT, JUDGE_EFFORT, MIN_P  # noqa: E402
import guide_batch  # noqa: E402  (KYD_GUIDE_BATCH=1: guide turns of same-target games share one call)
from kpg2 import GEN_SYS, GEN_SCHEMA, GUIDE_SYS, GUIDE_SCHEMA, clean_questions, gen_ok, fmt_history, judge, rebuild_history, resume_state  # noqa: E402
from tech_tree_arena.evaluation.research import _fmt_idea  # noqa: E402

REL = [
    "B is paper A itself, or a new version of A",
    "B shares A's core mechanism or main object (a follow-up, variant, extension, or competitor built on the same mechanism)",
    "B addresses the same problem or setting as A, with a different core mechanism",
    "B shares only the broad research area with A (e.g. both are about LLM post-training), not its problem or mechanism",
    "B is unrelated to A",
]
DROP = {3, 4}  # 0-based indices of answers after which A is removed

CTX_BLOCK = """
CONTEXT PAPER. You have read the paper below (paper A). The target B is some research paper; A may be B itself, \
closely related to B, or have nothing to do with B. Most papers are unrelated to any given paper, so do not assume a \
link. In your first turn you give probabilities for a fixed question on how B relates to A (field relation_p, one \
probability per category, in order):
{rel}
If the guide answers category 4 or 5, paper A is removed and you play as if you never saw it. If it answers 1-3, use A \
only as far as that answer says: for category 3, the problem is shared but the mechanism is not A's. Your other \
questions in the first turn must not depend on the relation answer.

PAPER A:
{ctx}
"""

KEEP_A = os.environ.get("KYD_KEEP_A") == "1"  # Q13: ask the relation question, never remove A
if KEEP_A:
    DROP = set()
    _old = "If the guide answers category 4 or 5, paper A is removed and you play as if you never saw it. If it answers 1-3, use A \
only as far as that answer says:"
    assert _old in CTX_BLOCK
    CTX_BLOCK = CTX_BLOCK.replace(_old, "Paper A stays in your prompt whatever the guide answers; after category 4 or 5 it tells you \
nothing specific about B. Use A only as far as the answer says:")

GEN_SCHEMA_REL = json.loads(json.dumps(GEN_SCHEMA))
GEN_SCHEMA_REL["properties"]["relation_p"] = {"type": "array", "items": {"type": "number"},
                                             "description": "Probabilities for relation categories 1-5, in order."}
GEN_SCHEMA_REL["required"] = GEN_SCHEMA["required"] + ["relation_p"]


def run(target_id: str, context_id: str | None, seed: int, out_path: str, max_turns: int = 25,
        gen_base: str = GEN_SYS, clean=clean_questions, protocol: str = "kpg3-keepA" if KEEP_A else "kpg3-relq", resume: dict | None = None) -> dict:
    P = {p["id"]: p for p in papers.load()}
    gold = P[target_id]["summary"]
    rel_txt = "\n".join(f"  {i+1}. {r}" for i, r in enumerate(REL))
    ctx_sys = gen_base + (CTX_BLOCK.format(rel=rel_txt, ctx=papers.flat(P[context_id]["summary"])) if context_id else "")
    gen_sys = ctx_sys
    guide_sys = GUIDE_SYS + "\n\nTARGET GOLD SUMMARY:\n" + papers.flat(gold)
    stats: dict = {}
    hist: list[dict] = []
    turns: list[dict] = []
    K = 0.0
    rec = {"protocol": protocol, "target": target_id, "context": context_id, "seed": seed, "max_turns": max_turns,
           "efforts": [GEN_EFFORT, GUIDE_EFFORT, JUDGE_EFFORT], "started": time.time(), "status": "running", "K": None,
           "relation": None, "context_dropped": False, "turns": turns, "stats": stats}
    t0 = 0
    if resume is not None:
        rec, turns, stats, K, t0 = resume_state(resume, max_turns)
        hist, dropped = rebuild_history(turns, DROP)
        if dropped or rec.get("context_dropped"):
            gen_sys = gen_base

    def save():
        tmp = out_path + ".tmp"
        json.dump(rec, open(tmp, "w"), indent=1)
        os.replace(tmp, out_path)

    for t in range(t0, max_turns):
        ask_rel = context_id is not None and t == 0
        schema = GEN_SCHEMA_REL if ask_rel else GEN_SCHEMA

        def gok(o, ask_rel=ask_rel):
            return bool(clean(o)) and len(str(o.get("candidate", {}).get("setting_and_object", "")).strip()) >= 30 and (not ask_rel or len(o.get("relation_p") or []) >= len(REL))
        g = carbon(gen_sys, f"[seed {seed}] Turn {t+1}.\nHistory of your questions and the guide's answers:\n"
                   f"{fmt_history(hist)}\n\nWrite your candidate, p_submit, and your next 1-4 questions"
                   + (", and relation_p." if ask_rel else "."), schema, "generator_turn", effort=GEN_EFFORT,
                   stats=stats, check=gok)
        qs = clean(g)
        if ask_rel:
            ps = [max(MIN_P, float(x)) for x in g["relation_p"][:len(REL)]]
            z = sum(ps)
            qs = [{"question": "How does the target paper B relate to the context paper A?", "fixed": True,
                   "options": [{"text": r, "p": p / z} for r, p in zip(REL, ps)]}] + qs[:3]
        ps_sub = min(0.95, max(MIN_P, float(g["p_submit"])))
        cand = g["candidate"]
        qtxt = "\n\n".join(f"Question {j+1}: {q['question']}\n" + "\n".join(
            f"  {i+1}. [p={o['p']:.3f}] {o['text']}" for i, o in enumerate(q["options"])) for j, q in enumerate(qs))
        rel_note = ("\n\nQuestion 1 is a fixed question about how the TARGET relates to the generator's context paper "
                    "A, shown here:\n" + papers.flat(P[context_id]["summary"]) +
                    "\nPick the category that is true of the target's central contribution." if ask_rel else "")
        gu_user = (f"Generator history:\n{fmt_history(hist)}\n\nGenerator's current candidate:\n{_fmt_idea(cand)}\n\n"
                   f"p_submit = {ps_sub:.3f}\n\n{qtxt}{rel_note}\n\nAnswer every question (option numbers in order) "
                   "and set submit.")

        def ok(o, n=len(qs)):
            a = o.get("answers") or []
            return len(a) >= n and all(1 <= int(a[j]) <= len(qs[j]["options"]) for j in range(n))
        gd = guide_batch.call(target_id, guide_sys, gu_user, GUIDE_SCHEMA, ok, GUIDE_EFFORT, stats)
        turn = {"t": t + 1, "candidate": cand, "p_submit": ps_sub, "questions": qs, "gen_analysis": g.get("analysis", ""),
                "guide_reason": gd["reason"], "submit_flag": bool(gd["submit"])}
        if gd["submit"]:
            v = judge(gold, cand, stats)
            turn["preview"] = {"recovered": bool(v["recovered"]), "judge_reason": v["reason"]}
            if v["recovered"]:
                cost = -math.log2(ps_sub)
                K += cost
                turn.update(cost=cost, K=K, outcome="SUBMIT")
                turns.append(turn)
                rec.update(status="passed", K=K, final=cand)
                break
        cost = -math.log2(1 - ps_sub)
        ans = []
        for j, q in enumerate(qs):
            i = int(gd["answers"][j]) - 1
            cost += -math.log2(q["options"][i]["p"])
            ans.append(i + 1)
            if q.get("fixed"):
                rec["relation"] = i + 1
                if i in DROP:
                    rec["context_dropped"] = True
                    gen_sys = gen_base  # A removed; the relation answer is not kept in history (it names A)
                    continue
                hist.append({"question": "How does B relate to context paper A?", "answer": q["options"][i]["text"]})
                continue
            hist.append({"question": q["question"], "answer": q["options"][i]["text"]})
        K += cost
        turn.update(answers=ans, cost=cost, K=K, outcome="ANSWER")
        turns.append(turn)
        rec["K_partial"] = K
        save()
    else:
        rec.update(status="failed", K=float("inf"), K_partial=K)
    rec["finished"] = time.time()
    save()
    return rec
