"""Batched guide calls: the guide turns of several games with the same target go into one Carbon call.

Owner 2026-11-28: Carbon is bound by calls per minute, so pack work into fewer calls (「就是塞进一块问」). The generator
calls stay one per game (seeds must stay independent); the guide only reports the truth about the target, and games
with the same target share its gold summary, so one guide call can answer the current questions of every waiting game.

On when KYD_GUIDE_BATCH=1. kbatch.py marks each running game with enter(target)/leave(target). A batch for a target is
sent when every running game of that target is waiting, when it holds MAX_BATCH games, or when its oldest request has
waited WINDOW_S seconds. A batch reply that fails its check falls back to one call per game. Each game's stats get its
share of the batched call (calls, tokens and latency divided by the batch size)."""
import os
import threading
import time

import kpg

ON = os.environ.get("KYD_GUIDE_BATCH") == "1"
MAX_BATCH = int(os.environ.get("KYD_GUIDE_BATCH_MAX", "8"))
WINDOW_S = float(os.environ.get("KYD_GUIDE_BATCH_WINDOW", "90"))

BATCH_NOTE = """

BATCHED TURN. This message holds the current turn of several independent games for this same target, marked \
=== GAME 1 ===, === GAME 2 ===, ... Each game has its own generator, history, candidate and questions. Treat every \
game on its own, exactly as if it were the only one: never let one game's questions, candidate or history affect \
your answers or your submit flag in another game. Return one entry per game, in order, with its game number."""

_cv = threading.Condition()
_active: dict[str, int] = {}
_pending: dict[str, list] = {}


def enter(target: str) -> None:
    with _cv:
        _active[target] = _active.get(target, 0) + 1


def leave(target: str) -> None:
    with _cv:
        _active[target] = max(0, _active.get(target, 0) - 1)
        _cv.notify_all()   # the games left behind may now all be waiting


def _schema(item_schema: dict) -> dict:
    item = {**item_schema, "properties": {"game": {"type": "integer"}, **item_schema["properties"]},
            "required": ["game", *item_schema["required"]]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"games": {"type": "array", "items": item}}, "required": ["games"]}


def _send(batch: list, effort: str) -> None:
    """batch: list of request dicts {sys, user, check, schema, stats, out, done}. Fills out and sets done."""
    if len(batch) == 1:
        r = batch[0]
        try:
            r["out"] = kpg.carbon(r["sys"], r["user"], r["schema"], "guide_answers", effort=effort, stats=r["stats"], check=r["check"])
        except Exception as e:  # noqa: BLE001
            r["err"] = e
        r["done"].set()
        return
    user = "\n\n".join(f"=== GAME {i + 1} ===\n{r['user']}" for i, r in enumerate(batch))

    def ok(o):
        g = sorted(o.get("games") or [], key=lambda x: int(x.get("game", 0)))
        return len(g) == len(batch) and all(int(x["game"]) == i + 1 and r["check"](x) for i, (x, r) in enumerate(zip(g, batch)))
    st: dict = {}
    try:
        o = kpg.carbon(batch[0]["sys"] + BATCH_NOTE, user, _schema(batch[0]["schema"]), "guide_answers_batch",
                       effort=effort, stats=st, check=ok, tries=3)
        g = sorted(o["games"], key=lambda x: int(x["game"]))
        k = len(batch)
        for x, r in zip(g, batch):
            r["out"] = {key: v for key, v in x.items() if key != "game"}
            with kpg._stats_lock:
                for key in ("calls", "in_tok", "out_tok", "latency_s", "errors"):
                    if key in st:
                        r["stats"][key] = r["stats"].get(key, 0) + st[key] / k
                r["stats"]["guide_batched"] = r["stats"].get("guide_batched", 0) + 1
                r["stats"]["guide_batch_size_sum"] = r["stats"].get("guide_batch_size_sum", 0) + k
            r["done"].set()
    except Exception:  # noqa: BLE001 - batch failed its check three times: one call per game
        for r in batch:
            _send([r], effort)


def call(target: str, guide_sys: str, user: str, schema: dict, check, effort: str, stats: dict) -> dict:
    if not ON:
        return kpg.carbon(guide_sys, user, schema, "guide_answers", effort=effort, stats=stats, check=check)
    r = {"sys": guide_sys, "user": user, "check": check, "schema": schema, "stats": stats, "t": time.time(),
         "done": threading.Event()}
    with _cv:
        _pending.setdefault(target, []).append(r)
        _cv.notify_all()
        while not r["done"].is_set() and r in _pending.get(target, []):
            q = _pending[target]
            ready = len(q) >= max(1, _active.get(target, 1)) or len(q) >= MAX_BATCH or time.time() - q[0]["t"] >= WINDOW_S
            if ready and q[0] is r:   # the oldest waiting game sends the batch
                batch = q[:MAX_BATCH]
                del q[:len(batch)]
                _cv.notify_all()
                break
            _cv.wait(timeout=2.0)
        else:
            batch = None
    if batch is not None:
        _send(batch, effort)
    r["done"].wait()
    if "err" in r:
        raise r["err"]
    return r["out"]
