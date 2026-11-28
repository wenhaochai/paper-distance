"""The 127 Priced Guidance papers (development40 + test87): ids, titles, gold summaries as text."""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, glob, os
PACKS = ROOT + "/third_party/priced-guidance/src/tech_tree_arena/data/target_packs"

def load():
    out = []
    for pack in ("development40", "test87"):
        for f in sorted(glob.glob(f"{PACKS}/{pack}/secret/gold/*.json")):
            d = json.load(open(f))
            out.append({"id": d["arxiv_id"], "pack": pack, "title": d["summary"]["title"], "summary": d["summary"]})
    return out

def flat(x, depth=0):
    """Gold summary JSON -> plain text (keys as headings)."""
    if isinstance(x, dict):
        return "\n".join(f"{k}: {flat(v, depth+1)}" if not isinstance(v, (dict, list)) else f"{k}:\n{flat(v, depth+1)}" for k, v in x.items())
    if isinstance(x, list):
        return "\n".join(flat(v, depth+1) for v in x)
    return str(x)
