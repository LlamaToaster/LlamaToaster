#!/usr/bin/env python3
# Summary of results.jsonl: memory error at full placement and layer agreement
# of the --fit search, overall and per architecture; worst models.
# usage: python summary.py results.jsonl [more.jsonl ...]  (PYTHONIOENCODING=utf-8 on Windows)
import json, sys, collections, statistics as st

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f, encoding="utf-8") if l.strip()]
full = collections.defaultdict(list)      # arch -> [calc - llama, MiB]
agree = collections.defaultdict(lambda: [0, 0, 0, 0])  # arch -> [same, calc more, calc less, n]
worst = []
errors = collections.Counter()
for r in rows:
    if r.get("error"): errors[r["error"][:60]] += 1; continue
    for p in r["points"]:
        fl, fs = p["full"]["llama"], p["full"]["sim"]
        if fl and fs and fl.get("dev") is not None:
            d = fs["dev"] - fl["dev"]; full[r["arch"]].append(d); full["ALL"].append(d)
            worst.append((abs(d), d, r["arch"], r["repo"], r["file"], p["ctx"], fl, fs))
        sl, ss = p["search"]["llama"], p["search"]["sim"]
        if not sl or sl.get("ngl") is None or not ss: continue
        lng = ss["total"] if sl["ngl"] == -1 or sl["ngl"] >= ss["total"] else sl["ngl"]
        for a in (r["arch"], "ALL"):
            g = agree[a]; g[3] += 1
            g[0 if ss["ngl"] == lng else 1 if ss["ngl"] > lng else 2] += 1

print(f"models {len(rows)}, failed {sum(errors.values())}")
for e, n in errors.most_common(8): print(f"  {n:4} {e}")
print("\narch                 pts  median  p90|abs|  layers same / calc more / calc less")
for a in sorted(full, key=lambda a: (a != "ALL", -len(full[a]))):
    ds = full[a]; g = agree[a]; ab = sorted(map(abs, ds))
    print(f"{a:20} {len(ds):4} {st.median(ds):7.0f} {ab[int(0.9 * (len(ab) - 1))]:8.0f}   {g[0]}/{g[3]}  {g[1]}  {g[2]}")
print("\nworst full-placement errors (calc - llama, MiB):")
for _, d, a, repo, f, ctx, fl, fs in sorted(worst, key=lambda t: t[0], reverse=True)[:15]:
    print(f"{d:+6} {a:14} {ctx:>8} {repo}/{f}  llama w/kv/c {fl['model']}/{fl['ctx']}/{fl['compute']}  calc kv/c {fs['kv']}/{fs['compute']}")
