import json, os
ROOT = os.path.dirname(os.path.abspath(__file__))
START = "2026-11-27T01:49:24Z"
ASC = "vllm-project/vllm-ascend"
WANT = {
 "sgl-project/sglang": [55681,56477,54420,53074,51566,51475,54804,57101,54724,54739,56799,56790,56791,57079],
 "vllm-project/vllm": [71024,69064,43671,71208,52184,66050,65991,73371,70751,69875],
 "vllm-project/vllm-ascend": [23131,24114,24215,13606,24378,24850],
}
idx = {}
for name, repo in (("discovery.json", None), ("discovery-ascend.json", ASC)):
    for it in json.load(open(os.path.join(ROOT, name), encoding="utf-8"))["items"]:
        r = it.get("repo", repo)
        if r: idx[(r, it["number"])] = it
for repo, nums in WANT.items():
    for n in nums:
        i = idx.get((repo, n))
        if not i:
            print("%-8s %6d NOT-IN-WINDOW" % (repo.split("/")[-1], n)); continue
        cls = "NEW" if i["created_at"] >= START else "old"
        print("%-8s %6d %s %-6s m=%-10s %s" % (repo.split("/")[-1], n, cls, i["state"], (i.get("merged_at") or "-")[:10], i["title"][:58]))
