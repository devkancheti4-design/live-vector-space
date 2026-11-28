"""Head-to-head: graphify vs lvs (map + lookups) on the same question sets, graded by the bench's grader."""
import json, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("BENCH") or os.path.dirname(HERE)          # the bench folder: sets/, answers/, runs.json
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from grade import grade      # noqa: E402


RUNS = {}
for f in (os.path.join(B, "runs.json"), os.path.join(B, "h2h", "runs.json")):       # token totals saved from the transcripts
    if os.path.exists(f):
        RUNS.update(json.load(open(f)))
if not RUNS:
    from tokens import runs  # noqa: E402
    RUNS = runs()
TOK = {t: r["tokens"] for t, r in RUNS.items()}
MODELS = {t: r["model"] for t, r in RUNS.items()}

def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * (c - h):.1f}-{100 * (c + h):.1f}%"

def score(tag, key):
    path = f"{B}/answers/{tag}.txt"
    if not os.path.exists(path):
        return None
    rows = grade(path, f"{B}/sets/{key}_key.json")
    by = {}
    for r in rows:
        by.setdefault(r["kind"], [0, 0]); by[r["kind"]][0] += r["ok"]; by[r["kind"]][1] += 1
    return {"k": sum(r["ok"] for r in rows), "n": len(rows), "by": by, "tok": TOK.get(tag), "model": MODELS.get(tag)}

out = {}
print("== 48-question sets: lvs map + lookups vs graphify (same sets, same model, same grader)")
for arm, suffix in (("lvs", "map"), ("graphify", "graphify"), ("grep", "grep")):
    res = {f"{P}{s}": score(f"{P}{s}_{suffix}", f"{P}{s}") for P in "RP" for s in range(1, 6)}
    done = {t: r for t, r in res.items() if r}
    if not done:
        continue
    k = sum(r["k"] for r in done.values()); n = sum(r["n"] for r in done.values())
    kinds = {}
    for r in done.values():
        for kd, (a, b) in r["by"].items():
            kinds.setdefault(kd, [0, 0]); kinds[kd][0] += a; kinds[kd][1] += b
    toks = [r["tok"] for r in done.values() if r["tok"]]
    models = sorted({r["model"] for r in done.values() if r["model"]})
    print(f"  {arm:<9} runs={len(done)}  right {k}/{n} = {100 * k / n:.1f}% (95% {wilson(k, n)}); "
          f"{', '.join(f'{kd} {a}/{b}' for kd, (a, b) in sorted(kinds.items()))}; "
          f"tokens/session {min(toks):,}-{max(toks):,} (mean {st.mean(toks):,.0f}); models {models}")
    out[arm] = {t: r for t, r in done.items()}
if "lvs" in out and "graphify" in out:
    pairs = [(out["lvs"][t], out["graphify"][t]) for t in out["graphify"] if t in out["lvs"]]
    da = [100 * (a["k"] - b["k"]) / a["n"] for a, b in pairs]
    dt = [a["tok"] - b["tok"] for a, b in pairs if a["tok"] and b["tok"]]
    T = {4: 2.776, 9: 2.262}
    for label, xs, unit in (("accuracy, lvs minus graphify", da, " points"), ("tokens, lvs minus graphify", dt, " tokens")):
        if len(xs) >= 2:
            m, sd = st.mean(xs), st.stdev(xs); t = T.get(len(xs) - 1, 2.0)
            print(f"  paired over {len(xs)} sets, {label}: mean {m:+,.1f}{unit}, 95% CI {m - t * sd / math.sqrt(len(xs)):+,.1f} to {m + t * sd / math.sqrt(len(xs)):+,.1f}")
    print("  per set (lvs vs graphify):", ", ".join(f"{t} {out['lvs'][t]['k']}-{out['graphify'][t]['k']}" for t in sorted(out["graphify"])))
for tag, key in (("R1_map2", "R1"), ("P1_map2", "P1")):
    r = score(tag, key)
    if r:
        old = score(tag.replace("map2", "map"), key)
        print(f"  drift check {tag}: {r['k']}/48 now vs {old['k']}/48 in the 66-run bench; tokens {r['tok']:,} vs {old['tok']:,}; model {r['model']}")
print("\n== same-size views, 10 architecture questions (5 runs per repo)")
for v, name in (("a", "lvs map view"), ("g", "graphify report view"), ("b", "docstrings"), ("c", "file tree"), ("d", "raw code")):
    tot_k = tot_n = 0; per = {}
    for P in "RP":
        res = [score(f"{P}V{v}{i}", f"{P}U") for i in range(1, 6)]
        res = [r for r in res if r]
        per[P] = [r["k"] for r in res]
        tot_k += sum(r["k"] for r in res); tot_n += sum(r["n"] for r in res)
    if tot_n:
        print(f"  {name:<22} {tot_k}/{tot_n} = {100 * tot_k / tot_n:.0f}% (95% {wilson(tot_k, tot_n)}); reef {per['R']}, PRAXIST {per['P']}")
