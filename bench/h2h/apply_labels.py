"""Parse the community names with graphify's own parser and save them where graphify keeps labels."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
from graphify.llm import _parse_label_response
from graphify.cluster import community_member_sigs

graph_json, prefix = Path(sys.argv[1]), sys.argv[2]
meta = json.load(open(prefix + "_meta.json"))
labels = {}
for i in range(1, meta["batches"] + 1):
    batch_cids = [int(m.group(1)) for m in re.finditer(r"(?m)^(\d+): ", open(f"{prefix}_batch{i}.txt", encoding="utf-8").read())]
    got = _parse_label_response(open(f"{prefix}_answer{i}.json", encoding="utf-8").read(), batch_cids)
    labels.update(got)
    print(f"batch {i}: {len(got)}/{len(batch_cids)} named")
missing = [c for c in meta["cids"] if c not in labels]
raw = json.load(open(graph_json, encoding="utf-8"))
communities = defaultdict(list)
for n in raw["nodes"]:
    if n.get("community") is not None:
        communities[int(n["community"])].append(n["id"])
out = graph_json.parent
json.dump({str(k): v for k, v in sorted(labels.items())}, open(out / ".graphify_labels.json", "w"), indent=1)
json.dump({str(k): v for k, v in community_member_sigs(dict(communities)).items()}, open(out / ".graphify_labels.json.sig", "w"))
print(f"{len(labels)} of {len(meta['cids'])} communities named; missing: {missing[:10]}")
print("examples:", [labels[c] for c in list(labels)[:8]])
