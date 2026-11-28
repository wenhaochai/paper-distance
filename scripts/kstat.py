"""Print status of kpg run files: kstat.py FILE... [-v]"""
import json, sys
v = "-v" in sys.argv
for f in [a for a in sys.argv[1:] if a != "-v"]:
    try: d = json.load(open(f))
    except Exception as e: print(f, "unreadable", e); continue
    s = d["stats"]
    print(f"{f.split('/')[-1]:45s} {d['status']:8s} K={d.get('K') if d.get('K') is not None else d.get('K_partial', 0):.1f} "
          f"turns={len(d['turns'])} calls={s.get('calls',0)} err={s.get('errors',0)} s/call={s.get('latency_s',0)/max(1,s.get('calls',1)):.0f}")
    if v:
        for t in d["turns"]:
            if "questions" in t:  # kpg2
                print(f"   {t['t']:2d} ps={t['p_submit']:.3f} c={t['cost']:5.2f} K={t['K']:6.1f} sub={t['submit_flag']} {t.get('outcome')} pv={t.get('preview',{}).get('recovered')}")
                for q, a in zip(t["questions"], t.get("answers") or []):
                    o = q["options"][a-1]
                    print(f"        p={o['p']:.2f} | {q['question'][:60]} -> {o['text'][:55]}")
                continue
            ans = t.get("answer") or t.get("choice")
            print(f"   {t['t']:2d} ps={t['p_submit']:.3f} c={t['cost']:5.2f} K={t['K']:6.1f} pv={len(t['previews'])} | {t['question'][:70]} -> {str(ans)[:60]}")
