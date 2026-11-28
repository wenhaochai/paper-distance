"""Title-only recall audit of the 127 papers with Gemini 4 Carbon, batched.
Same prompts and threshold as 2610.04976 App. B.1 / tools/target_packs/title_recall_memorization.py, but one call
recalls a chunk of titles and one call judges a chunk of (recall, gold) pairs.
Writes data/memo/batch_recall.json, data/memo/batch_judge.json, data/memo/scores.csv.
"""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, sys, csv
sys.path.insert(0, ROOT + "/scripts")
import kpg, papers  # noqa: E402

CHUNK = 64
OUT = ROOT + "/data/memo"
P = papers.load()
for p in P:
    p["short"] = p["title"].split(":", 1)[0].strip() if ":" in p["title"] else p["title"]
chunks = [P[i:i + CHUNK] for i in range(0, len(P), CHUNK)]
stats = {}

REC_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {"items": {"type": "array", "items": {
    "type": "object", "additionalProperties": False,
    "properties": {"n": {"type": "integer"}, "summary": {"type": "string"}}, "required": ["n", "summary"]}}},
    "required": ["items"]}
JUD_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {"items": {"type": "array", "items": {
    "type": "object", "additionalProperties": False,
    "properties": {"n": {"type": "integer"}, "score": {"type": "integer"}, "explanation": {"type": "string"}},
    "required": ["n", "score", "explanation"]}}}, "required": ["items"]}


def full(k):
    return lambda o: len({int(i["n"]) for i in o.get("items", [])}) >= k


recalls = {}
for ch in chunks:
    titles = "\n".join(f"{i+1}. {p['short']}" for i, p in enumerate(ch))
    user = ("For EACH numbered research-paper title below, summarize the paper with that title. Cover its research "
            "problem, proposed method, technical approach, and main findings, in at most 100 words. If you do not know "
            "the paper, write your best guess from the title alone. Treat every title independently.\n\nPAPER TITLES:\n"
            + titles)
    o = kpg.carbon("You write concise, technically substantive summaries of research papers. Return only the requested "
                   "structured output.", user, REC_SCHEMA, "title_only_recall_batch", effort="high", stats=stats,
                   check=full(len(ch)))
    for it in o["items"]:
        n = int(it["n"])
        if 1 <= n <= len(ch):
            recalls[ch[n - 1]["id"]] = it["summary"]
json.dump(recalls, open(f"{OUT}/batch_recall.json", "w"), indent=1)
print("recalls", len(recalls), stats, flush=True)

judged = {}
for ch in chunks:
    blocks = []
    for i, p in enumerate(ch):
        blocks.append(f"=== PAPER {i+1} ===\nPAPER TITLE:\n{p['short']}\n\nRECALLED SUMMARY:\n{recalls.get(p['id'], '(none)')}"
                      f"\n\nGOLDEN SUMMARY:\n{json.dumps(p['summary'], ensure_ascii=False)}")
    user = ("For EACH numbered paper below, compare the recalled summary with the golden summary. Rate how closely the "
            "recalled summary captures the paper's actual research problem, proposed method, technical approach, and "
            "main findings. Ignore differences in wording, organization, and level of detail. Return a similarity score "
            "from 0 to 100 and a one-sentence explanation for every paper. Judge each paper independently.\n\n"
            + "\n\n".join(blocks))
    o = kpg.carbon("You are a fixed evaluator of paper-summary similarity. Compare content, not prose style. Apply the "
                   "same standard to every paper. Return only the requested structured output.", user, JUD_SCHEMA,
                   "summary_similarity_batch", effort="high", stats=stats, check=full(len(ch)))
    for it in o["items"]:
        n = int(it["n"])
        if 1 <= n <= len(ch):
            judged[ch[n - 1]["id"]] = {"score": int(it["score"]), "explanation": it["explanation"]}
json.dump(judged, open(f"{OUT}/batch_judge.json", "w"), indent=1)
with open(f"{OUT}/scores.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arxiv_id", "pack", "title", "score"])
    for p in P:
        w.writerow([p["id"], p["pack"], p["title"], judged.get(p["id"], {}).get("score", "")])
sc = [v["score"] for v in judged.values()]
print("judged", len(judged), "mean %.1f" % (sum(sc) / len(sc)), ">=80:", sum(s >= 80 for s in sc), stats, flush=True)
for p in P:
    s = judged.get(p["id"], {}).get("score", -1)
    if s >= 50:
        print(s, p["id"], p["title"][:80])
