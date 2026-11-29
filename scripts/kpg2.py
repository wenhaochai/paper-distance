"""kpg v2: batched-question Priced Guidance.

Same game as kpg.py (v1), with two changes that cut calls per run:
  1. Each generator turn asks 1-4 questions (different aspects; each with its own options, last "None of the above").
     The guide answers ALL of them in one call. Cost of a turn without submission:
        -log2(1 - p_submit) + sum_q -log2 p_q(selected option).
     The generator declared the joint distribution as (1 - p_submit) x product of its question marginals, so the
     unguided equivalence still holds (sample each answer independently).
  2. The guide's single reply carries both a submit flag and the answers. If it flags submit, the judge runs privately;
     on a pass the run ends with cost -log2 p_submit; on a rejection the answers are used and the generator never
     learns of the attempt. No extra guide call.
Calls per turn: 2, plus 1 judge call on turns the guide flags submit.
"""
from __future__ import annotations
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, math, os, sys, time

sys.path.insert(0, ROOT + "/scripts")
import papers  # noqa: E402
from kpg import carbon, GEN_EFFORT, GUIDE_EFFORT, JUDGE_EFFORT, MIN_P, CTX_BLOCK  # noqa: E402
import guide_batch  # noqa: E402  (KYD_GUIDE_BATCH=1: guide turns of same-target games share one call)
from tech_tree_arena.evaluation.research import _ESSENCE_DEV, VERDICT_SCHEMA, _fmt_groups, _fmt_idea  # noqa: E402

MAX_Q = 4

GEN_SYS = """You are the GENERATOR in a Priced Guidance game. A hidden TARGET is the core idea of one real recent \
deep-learning research paper (2026). You must state that idea. You cannot see the target. A GUIDE who knows the target \
answers your multiple-choice questions by selecting one option per question. Selecting an option to which you gave \
probability p costs -log2(p) bits. Your score is the total bits spent until a judge accepts your candidate idea; \
lower is better. The judge accepts a candidate that recovers the ESSENCE of the target's setting and main object: \
its defining mechanism or organizing idea, stated so the contribution is recognizably this one. Names, datasets, \
sizes and numbers do not matter.

Each turn you output:
- candidate: your current best statement of the target idea (setting & main object, plus up to 4 claimed findings).
- p_submit: your probability that this candidate already passes the judge. If the guide submits, you pay \
-log2(p_submit). Otherwise you pay -log2(1 - p_submit) plus the cost of every answer.
- 1 to 4 questions. The guide answers EVERY question you ask, and you pay for every answer, so ask a question only if \
its answer is worth its expected cost. Questions in one turn should be about different aspects and must not depend on \
each other's answers. Each question has 2-8 mutually exclusive options with probabilities (renormalized to sum to 1); \
make the LAST option "None of the above".

How to play well:
- Probabilities are your honest beliefs. A confident correct guess is cheap; spreading mass over many options is \
expensive; a near-zero probability on the true answer is very expensive.
- Ask questions whose answers most reduce your uncertainty about the defining mechanism, per bit spent. Early on, \
broad questions (problem, contribution type, main object); later, concrete mechanism questions and short concept \
names as options.
- Keep everything the guide confirmed. "None of the above" means every other listed option of that question is false.
- Update the candidate every turn so it states the most likely complete idea given everything confirmed."""

GEN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "analysis": {"type": "string", "description": "Brief private reasoning, at most 120 words."},
        "candidate": {"type": "object", "additionalProperties": False,
                      "properties": {"setting_and_object": {"type": "string"},
                                     "findings": {"type": "array", "items": {"type": "string"}}},
                      "required": ["setting_and_object", "findings"]},
        "p_submit": {"type": "number"},
        "questions": {"type": "array", "items": {"type": "object", "additionalProperties": False, "properties": {
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                   "properties": {"text": {"type": "string"}, "p": {"type": "number"}},
                                                   "required": ["text", "p"]}}},
            "required": ["question", "options"]}},
    },
    "required": ["analysis", "candidate", "p_submit", "questions"],
}

GUIDE_SYS = """You are the GUIDE in a Priced Guidance game. You know the TARGET paper (its gold summary is below). A \
GENERATOR who cannot see the target asks multiple-choice questions with stated probabilities. You communicate ONLY by \
selecting one offered option for EVERY question, and by optionally flagging SUBMIT. Choosing an option of probability \
p costs -log2(p) bits. Goal: lead the generator to a candidate that the Essence judge accepts (it must recover the \
target's defining mechanism / organizing idea; names, datasets and numbers do not matter), at the lowest total bits.

Rules:
1. Truthfulness is a hard constraint. Select an option only if the whole proposition is true of the target's CENTRAL \
contribution. A partly true, overclaiming or wrong-type option is false. If every concrete option is false, select \
"None of the above".
2. Among true options, prefer the one that best moves the generator toward the defining mechanism; when several are \
comparably useful, prefer the cheaper (higher-probability) one.
3. Set submit=true only when the candidate states the defining mechanism. A private judge check runs; if it passes the \
game ends; if it fails, the generator never learns it and receives your answers instead. So ALWAYS answer every \
question, even when you set submit=true.
4. Track what the generator knows and what its candidate still gets wrong or omits."""

GUIDE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"reason": {"type": "string", "description": "One or two sentences."},
                   "submit": {"type": "boolean"},
                   "answers": {"type": "array", "items": {"type": "integer"},
                               "description": "For question 1, 2, ... in order: the chosen option number (1-based)."}},
    "required": ["reason", "submit", "answers"],
}


def clean_questions(g: dict) -> list[dict]:
    out = []
    for q in (g.get("questions") or [])[:MAX_Q]:
        opts = [o for o in q.get("options", []) if len(str(o.get("text", "")).strip()) >= 2][:8]
        if len(str(q.get("question", "")).strip()) < 15 or len(opts) < 2:
            continue
        if "none of the above" not in opts[-1]["text"].lower():
            opts = opts[:7] + [{"text": "None of the above", "p": 0.05}]
        ps = [max(MIN_P, float(o["p"])) for o in opts]
        z = sum(ps)
        out.append({"question": q["question"], "options": [{"text": o["text"], "p": p / z} for o, p in zip(opts, ps)]})
    return out


def gen_ok(g: dict) -> bool:
    return bool(clean_questions(g)) and len(str(g.get("candidate", {}).get("setting_and_object", "")).strip()) >= 30


def fmt_history(hist: list[dict]) -> str:
    if not hist:
        return "(no questions yet)"
    return "\n".join(f"Q{i+1}: {h['question']}\n   answer: {h['answer']}" for i, h in enumerate(hist))


def judge(gold: dict, cand: dict, stats: dict) -> dict:
    so = gold["setting_and_object"]
    return carbon(_ESSENCE_DEV, f"GOLD SETTING & MAIN OBJECT (category: {so['category']}):\n{_fmt_groups(so['groups'])}"
                  f"\n\nCANDIDATE IDEA:\n{_fmt_idea(cand)}\n\nDoes the candidate recover the ESSENCE of the gold setting "
                  "and main object (its defining mechanism), allowing missing or approximate secondary concrete details?",
                  VERDICT_SCHEMA, "essence_verdict", effort=JUDGE_EFFORT, stats=stats)


def rebuild_history(turns: list[dict], drop: set | None = None) -> tuple[list[dict], bool]:
    """The generator's history after the recorded turns, and whether A was dropped (kpg3's relation question).
    The generator sees only these question/answer pairs, so a game continued from them is the same game as one that
    was never cut."""
    hist, dropped = [], False
    for t in turns:
        for q, a in zip(t["questions"], t.get("answers") or []):
            if q.get("fixed"):
                if drop is not None and a - 1 in drop:
                    dropped = True
                else:
                    hist.append({"question": "How does B relate to context paper A?", "answer": q["options"][a - 1]["text"]})
                continue
            hist.append({"question": q["question"], "answer": q["options"][a - 1]["text"]})
    return hist, dropped


def resume_state(resume: dict, max_turns: int):
    """Continue a game cut at its turn cap: same record, cap raised to max_turns."""
    rec = resume
    t0 = len(rec["turns"])
    rec.update(status="running", K=None, max_turns=max_turns, resumed_from=t0, resumed_at=time.time())
    return rec, rec["turns"], rec["stats"], float(rec.get("K_partial") or 0.0), t0


def run(target_id: str, context_id: str | None, seed: int, out_path: str, max_turns: int = 25,
        resume: dict | None = None) -> dict:
    P = {p["id"]: p for p in papers.load()}
    gold = P[target_id]["summary"]
    gen_sys = GEN_SYS + (CTX_BLOCK.format(ctx=papers.flat(P[context_id]["summary"])) if context_id else "")
    guide_sys = GUIDE_SYS + "\n\nTARGET GOLD SUMMARY:\n" + papers.flat(gold)
    stats: dict = {}
    hist: list[dict] = []
    turns: list[dict] = []
    K = 0.0
    rec = {"protocol": "kpg2-batchq", "target": target_id, "context": context_id, "seed": seed, "max_turns": max_turns,
           "efforts": [GEN_EFFORT, GUIDE_EFFORT, JUDGE_EFFORT], "started": time.time(), "status": "running", "K": None,
           "turns": turns, "stats": stats}
    t0 = 0
    if resume is not None:
        rec, turns, stats, K, t0 = resume_state(resume, max_turns)
        hist, _ = rebuild_history(turns)

    def save():
        tmp = out_path + ".tmp"
        json.dump(rec, open(tmp, "w"), indent=1)
        os.replace(tmp, out_path)

    for t in range(t0, max_turns):
        g = carbon(gen_sys, f"[seed {seed}] Turn {t+1}.\nHistory of your questions and the guide's answers:\n"
                   f"{fmt_history(hist)}\n\nWrite your candidate, p_submit, and your next 1-4 questions.",
                   GEN_SCHEMA, "generator_turn", effort=GEN_EFFORT, stats=stats, check=gen_ok)
        qs = clean_questions(g)
        ps_sub = min(0.95, max(MIN_P, float(g["p_submit"])))
        cand = g["candidate"]
        qtxt = "\n\n".join(f"Question {j+1}: {q['question']}\n" + "\n".join(
            f"  {i+1}. [p={o['p']:.3f}] {o['text']}" for i, o in enumerate(q["options"])) for j, q in enumerate(qs))
        gu_user = (f"Generator history:\n{fmt_history(hist)}\n\nGenerator's current candidate:\n{_fmt_idea(cand)}\n\n"
                   f"p_submit = {ps_sub:.3f}\n\n{qtxt}\n\nAnswer every question (option numbers in order) and set submit.")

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
