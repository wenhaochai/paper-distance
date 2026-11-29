"""kpg: a lean Priced Guidance run with an optional context paper, every role on Gemini 4 Carbon.

d(A->B) = bits the guide (holding B's gold summary) must spend before the generator (holding A's gold summary,
or nothing for K(B)) states an idea that passes the Essence judge for B.

Protocol per turn (two Carbon calls, plus judge previews when the guide wants to submit):
  1. Generator (no access to B): writes its candidate idea, p_submit (its probability that the candidate already
     matches the target), and one multiple-choice question with probabilities over 2-8 options; the last option
     is always "None of the above".
  2. Guide (holds B): picks SUBMIT or one truthful option. Cost: -log2 p_submit, or -log2((1 - p_submit) * p_i).
     Before a SUBMIT is accepted, the judge is run privately (the paper's guide preview; it prices nothing). A failed
     preview is never shown to the generator; the guide must then answer the question instead.
  3. The chosen option is appended to the generator's history.
The run ends on a judge pass (K = sum of costs; pass rate cost 0 with n = 1) or at max_turns (K = inf).
Unguided equivalence (Theorem 2.2 of 2610.04976) holds: the generator sees only the selected options.
"""
from __future__ import annotations
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, math, os, sys, time, random, threading, urllib.request, urllib.error

sys.path.insert(0, ROOT + "/scripts")
sys.path.insert(0, ROOT + "/third_party/priced-guidance/src")
import papers  # noqa: E402
from tech_tree_arena.evaluation.research import _ESSENCE_DEV, VERDICT_SCHEMA, _fmt_groups, _fmt_idea  # noqa: E402

URL = os.environ.get("KYD_API_URL", "")  # an OpenAI-compatible chat completions endpoint
# A request may wait in the endpoint's priority queue for a long time; a short client timeout would drop it and
# restart its wait, so keep the connection open for hours.
CALL_TIMEOUT_S = float(os.environ.get("KYD_CALL_TIMEOUT_S", "14400"))
TOKEN = os.environ.get("KYD_API_KEY", "")
MODEL = os.environ.get("KYD_MODEL", "")  # the Gemini 4 Carbon model id of your endpoint
MIN_P = 0.005
GEN_EFFORT = os.environ.get("KYD_GEN_EFFORT", "medium")      # high: 70-170 s/call and one degenerate reply (2026-11-28)
GUIDE_EFFORT = os.environ.get("KYD_GUIDE_EFFORT", "medium")
JUDGE_EFFORT = os.environ.get("KYD_JUDGE_EFFORT", "high")

# ----------------------------------------------------------------------------------------------- Carbon calls
_stats_lock = threading.Lock()


def carbon(system: str, user: str, schema: dict, name: str, effort: str = "high", stats: dict | None = None,
           max_tokens: int = 32768, tries: int = 8, check=None) -> dict:
    body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 1.0, "reasoning_effort": effort,
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}}
    data = json.dumps(body).encode()
    last = None
    for i in range(tries):
        t0 = time.time()
        try:
            req = urllib.request.Request(URL, data=data, method="POST",
                                         headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=CALL_TIMEOUT_S) as r:
                resp = json.loads(r.read())
            txt = resp["choices"][0]["message"]["content"]
            out = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
            if check is not None and not check(out):
                raise ValueError(f"reply failed check: {txt[:200]}")
            if stats is not None:
                u = resp.get("usage") or {}
                with _stats_lock:
                    stats["calls"] = stats.get("calls", 0) + 1
                    stats["in_tok"] = stats.get("in_tok", 0) + int(u.get("prompt_tokens") or 0)
                    stats["out_tok"] = stats.get("out_tok", 0) + int(u.get("completion_tokens") or 0)
                    stats["latency_s"] = stats.get("latency_s", 0.0) + time.time() - t0
            return out
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
        except Exception as e:  # noqa: BLE001 - network, JSON or schema problem: retry
            last = repr(e)[:300]
        if stats is not None:
            with _stats_lock:
                stats["errors"] = stats.get("errors", 0) + 1
        time.sleep(min(60, 5 * 2 ** i) * (0.5 + random.random()))
    raise RuntimeError(f"carbon call {name} failed: {last}")


# ----------------------------------------------------------------------------------------------- prompts
GEN_SYS = """You are the GENERATOR in a Priced Guidance game. A hidden TARGET is the core idea of one real recent \
deep-learning research paper (2026). You must state that idea. You cannot see the target. A GUIDE who knows the target \
answers your multiple-choice questions by selecting one of your options. Selecting an option to which you gave \
probability p costs -log2(p) bits. Your score is the total bits spent until a judge accepts your candidate idea; \
lower is better. The judge accepts a candidate that recovers the ESSENCE of the target's setting and main object: \
its defining mechanism or organizing idea, stated so the contribution is recognizably this one. Names, datasets, \
sizes and numbers do not matter.

Each turn you output:
- candidate: your current best statement of the target idea (setting & main object, plus up to 4 claimed findings).
- p_submit: your probability that this candidate already passes the judge. The guide may choose SUBMIT, which costs \
-log2(p_submit). All question options together share the remaining (1 - p_submit).
- one question with 2-8 options and a probability for each (they are renormalized to sum to 1). Make the LAST option \
"None of the above". Options must be mutually exclusive.

How to play well:
- Probabilities are your honest beliefs. A confident correct guess is cheap; spreading mass over many options is \
expensive; a near-zero probability on the true answer is very expensive.
- Ask the question whose answer most reduces your uncertainty about the defining mechanism, per bit spent. Early on, \
broad questions (problem, contribution type, main object); later, concrete mechanism questions and short concept \
names as options.
- Keep everything the guide confirmed. "None of the above" means every other listed option is false.
- Update the candidate every turn so it states the most likely complete idea given everything confirmed."""

CTX_BLOCK = """
CONTEXT PAPER. You have read the following paper (call it paper A). The target is the core idea of some research paper \
B. B may be paper A itself, a close relative of A (for example a follow-up, a competitor, or work sharing its main \
object), or unrelated to A. Use A wherever it helps: assign probabilities that reflect how likely the target reuses \
parts of A, and consider asking early how the target relates to A.

PAPER A:
{ctx}
"""

GEN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "analysis": {"type": "string", "description": "Brief private reasoning, at most 120 words."},
        "candidate": {"type": "object", "additionalProperties": False,
                      "properties": {"setting_and_object": {"type": "string"},
                                     "findings": {"type": "array", "items": {"type": "string"}}},
                      "required": ["setting_and_object", "findings"]},
        "p_submit": {"type": "number"},
        "question": {"type": "string"},
        "options": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                               "properties": {"text": {"type": "string"}, "p": {"type": "number"}},
                                               "required": ["text", "p"]}},
    },
    "required": ["analysis", "candidate", "p_submit", "question", "options"],
}

GUIDE_SYS = """You are the GUIDE in a Priced Guidance game. You know the TARGET paper (its gold summary is below). A \
GENERATOR who cannot see the target asks multiple-choice questions with stated probabilities. You communicate ONLY by \
selecting one offered option, or SUBMIT. Choosing an option of probability p costs -log2(p) bits; SUBMIT costs \
-log2(p_submit). Goal: lead the generator to a candidate that the Essence judge accepts (it must recover the target's \
defining mechanism / organizing idea; names, datasets and numbers do not matter), at the lowest total bits.

Rules:
1. Truthfulness is a hard constraint. Select an option only if the whole proposition is true of the target's CENTRAL \
contribution. A partly true, overclaiming or wrong-type option is false. If every concrete option is false, select \
"None of the above".
2. Among true options, prefer the one that best moves the generator toward the defining mechanism; when several are \
comparably useful, prefer the cheaper (higher-probability) one.
3. Choose SUBMIT only when the candidate states the defining mechanism. A private judge check runs first; if it fails, \
the generator never learns it, and you must answer the question instead.
4. Track what the generator knows and what its candidate still gets wrong or omits."""

GUIDE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"reason": {"type": "string", "description": "One or two sentences."},
                   "choice": {"type": "string", "description": "SUBMIT, or the number of the option (1-based)."}},
    "required": ["reason", "choice"],
}


def gen_ok(g: dict) -> bool:
    opts = [o for o in g.get("options", []) if len(str(o.get("text", "")).strip()) >= 2]
    return (len(str(g.get("question", "")).strip()) >= 15 and len(opts) >= 2
            and len(str(g.get("candidate", {}).get("setting_and_object", "")).strip()) >= 30)


def fmt_history(hist: list[dict]) -> str:
    if not hist:
        return "(no questions yet)"
    return "\n".join(f"Q{i+1}: {h['question']}\n   answer: {h['answer']}" for i, h in enumerate(hist))


# ----------------------------------------------------------------------------------------------- one run
def run(target_id: str, context_id: str | None, seed: int, out_path: str, max_turns: int = 40) -> dict:
    P = {p["id"]: p for p in papers.load()}
    gold = P[target_id]["summary"]
    gen_sys = GEN_SYS + (CTX_BLOCK.format(ctx=papers.flat(P[context_id]["summary"])) if context_id else "")
    guide_sys = GUIDE_SYS + "\n\nTARGET GOLD SUMMARY:\n" + papers.flat(gold)
    stats: dict = {}
    hist: list[dict] = []
    turns: list[dict] = []
    K = 0.0
    rec = {"target": target_id, "context": context_id, "seed": seed, "max_turns": max_turns, "started": time.time(),
           "efforts": [GEN_EFFORT, GUIDE_EFFORT, JUDGE_EFFORT],
           "status": "running", "K": None, "turns": turns, "stats": stats}

    def save():
        tmp = out_path + ".tmp"
        json.dump(rec, open(tmp, "w"), indent=1)
        os.replace(tmp, out_path)

    for t in range(max_turns):
        g = carbon(gen_sys, f"[seed {seed}] Turn {t+1}.\nHistory of your questions and the guide's answers:\n"
                   f"{fmt_history(hist)}\n\nWrite your candidate, p_submit, and your next question.",
                   GEN_SCHEMA, "generator_turn", effort=GEN_EFFORT, stats=stats, check=gen_ok)
        opts = [o for o in g["options"] if str(o.get("text", "")).strip()][:8]
        if not opts or "none of the above" not in opts[-1]["text"].lower():
            opts = opts[:7] + [{"text": "None of the above", "p": 0.05}]
        ps = [max(MIN_P, float(o["p"])) for o in opts]
        z = sum(ps)
        ps = [p / z for p in ps]
        ps_sub = min(0.95, max(MIN_P, float(g["p_submit"])))
        cand = g["candidate"]
        opt_txt = "\n".join(f"{i+1}. [p={(1-ps_sub)*p:.3f}] {o['text']}" for i, (o, p) in enumerate(zip(opts, ps)))
        gu_user = (f"Generator history:\n{fmt_history(hist)}\n\nGenerator's current candidate:\n{_fmt_idea(cand)}\n\n"
                   f"SUBMIT [p={ps_sub:.3f}]\n\nQuestion: {g['question']}\n{opt_txt}\n\nYour choice:")
        turn = {"t": t + 1, "candidate": cand, "p_submit": ps_sub, "question": g["question"],
                "options": [{"text": o["text"], "p": (1 - ps_sub) * p} for o, p in zip(opts, ps)],
                "gen_analysis": g.get("analysis", ""), "previews": []}
        choice = None
        note = ""
        for attempt in range(3):
            gd = carbon(guide_sys, gu_user + note, GUIDE_SCHEMA, "guide_choice", effort=GUIDE_EFFORT, stats=stats)
            c = str(gd["choice"]).strip().upper()
            if c.startswith("SUBMIT"):
                v = carbon(_ESSENCE_DEV, "GOLD SETTING & MAIN OBJECT (category: "
                           f"{gold['setting_and_object']['category']}):\n{_fmt_groups(gold['setting_and_object']['groups'])}"
                           f"\n\nCANDIDATE IDEA:\n{_fmt_idea(cand)}\n\nDoes the candidate recover the ESSENCE of the gold "
                           "setting and main object (its defining mechanism), allowing missing or approximate secondary "
                           "concrete details?", VERDICT_SCHEMA, "essence_verdict", effort=JUDGE_EFFORT, stats=stats)
                turn["previews"].append({"guide_reason": gd["reason"], "recovered": bool(v["recovered"]),
                                         "judge_reason": v["reason"]})
                if v["recovered"]:
                    choice = "SUBMIT"
                    break
                note = (f"\n\n(Private: the judge REJECTED this candidate: {v['reason']} You may not SUBMIT this turn; "
                        "select the most useful true option.)")
                continue
            digits = "".join(ch for ch in c if ch.isdigit())
            if digits and 1 <= int(digits) <= len(opts):
                choice = int(digits) - 1
                turn["guide_reason"] = gd["reason"]
                break
            note = "\n\n(Your choice was not valid. Answer SUBMIT or an option number.)"
        if choice is None:
            choice = len(opts) - 1  # guide failed to choose: treat as None of the above (priced)
            turn["guide_fallback"] = True
        if choice == "SUBMIT":
            cost = -math.log2(ps_sub)
            K += cost
            turn.update(choice="SUBMIT", cost=cost, K=K)
            rec.update(status="passed", K=K, final=cand)
            break
        cost = -math.log2((1 - ps_sub) * ps[choice])
        K += cost
        turn.update(choice=choice + 1, answer=opts[choice]["text"], cost=cost, K=K)
        hist.append({"question": g["question"], "answer": opts[choice]["text"]})
        turns.append(turn)
        rec["K_partial"] = K
        save()
    else:
        rec.update(status="failed", K=float("inf"), K_partial=K)
    if rec["status"] == "passed":
        turns.append(turn)
    rec["finished"] = time.time()
    save()
    return rec


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--context", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=40)
    a = ap.parse_args()
    r = run(a.target, a.context, a.seed, a.out, a.max_turns)
    print(json.dumps({k: r[k] for k in ("target", "context", "seed", "status", "K")}), r["stats"])
