"""Build graphify's own community-labeling prompts (llm.py's batch prompt) for a graph, one file per batch."""
import json, sys
from collections import defaultdict
from graphify.build import build_from_json
from graphify.analyze import god_nodes
from graphify.llm import _community_label_lines, _LABEL_TOP_K, _LABEL_BATCH_SIZE

graph_json, out_prefix = sys.argv[1], sys.argv[2]
raw = json.load(open(graph_json, encoding="utf-8"))
G = build_from_json(raw, directed=bool(raw.get("directed", False)))
communities = defaultdict(list)
for n in raw["nodes"]:
    if n.get("community") is not None:
        communities[int(n["community"])].append(n["id"])
gods = god_nodes(G)
lines, cids = _community_label_lines(G, dict(communities), gods, len(communities), _LABEL_TOP_K)
head = ("You are naming clusters in a knowledge graph. For each community below, "
        "return a concise 2-5 word plain-language name describing what it is about "
        "(e.g. \"Order Management\", \"Payment Flow\", \"Auth Middleware\"). "
        "Each input line is '<community id>: <representative member names>'. "
        "Respond ONLY with a JSON object mapping the community id (as a string) to "
        "its name - no prose, no markdown fences.\n\n")
batches = [lines[i:i + _LABEL_BATCH_SIZE] for i in range(0, len(lines), _LABEL_BATCH_SIZE)]
for i, batch in enumerate(batches, 1):
    open(f"{out_prefix}_batch{i}.txt", "w", encoding="utf-8").write(head + "\n".join(batch) + "\n")
json.dump({"cids": cids, "communities": len(communities), "batches": len(batches)}, open(f"{out_prefix}_meta.json", "w"))
print(f"{graph_json}: {len(communities)} communities, {len(cids)} to label, {len(batches)} batches")
