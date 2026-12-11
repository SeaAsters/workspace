# -*- coding: utf-8 -*-
"""Retarget copied scripts from the 2026-11-27 run to the 2026-12-11 run."""
import io
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
OLD_START = "2026-11-20T06:54:42Z"
NEW_START = "2026-11-27T01:49:24Z"


def patch(name, subs):
    path = os.path.join(ROOT, name)
    s = io.open(path, encoding="utf-8").read()
    for old, new in subs:
        if old not in s:
            print("MISS", name, old[:70].replace("\n", "\\n"))
            continue
        s = s.replace(old, new)
    io.open(path, "w", encoding="utf-8", newline="\n").write(s)
    print("patched", name)


patch("collect_commits.py", [(OLD_START, NEW_START)])
patch("discover_gh.py", [
    (OLD_START, NEW_START),
    ('START_DATE = "2026-11-20"', 'START_DATE = "2026-11-27"'),
    ('SPLITS = [("2026-11-20", "2026-11-23"), ("2026-11-23", "2026-11-25"), ("2026-11-25", "2026-11-28")]',
     'SPLITS = [("2026-11-27", "2026-12-01"), ("2026-12-01", "2026-12-05"), ("2026-12-05", "2026-12-08"), ("2026-12-08", "2026-12-12")]'),
])
patch("ghcli.py", [("updated:>=2026-11-20", "updated:>=2026-11-27")])

patch("analyze.py", [
    (OLD_START, NEW_START),
    ('    os.path.join(WS, "extract-hidden-status", "2026-11-20", "sglang", "sglang-extract-hidden-states-delta-2026-11-20.json"),',
     '    os.path.join(WS, "extract-hidden-status", "2026-11-27", "sglang", "sglang-extract-hidden-states-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "extract-hidden-status", "2026-11-27", "vllm&vllm-ascend", "vllm-extract-hidden-states-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "extract-hidden-status", "2026-11-20", "sglang", "sglang-extract-hidden-states-delta-2026-11-20.json"),'),
    ('    os.path.join(WS, "sample mask", "2026-11-20", "sample-mask-delta-2026-11-20.json"),',
     '    os.path.join(WS, "sample mask", "2026-11-27", "sample-mask-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "sample mask", "2026-11-20", "sample-mask-delta-2026-11-20.json"),'),
])

patch("build.py", [
    ("for the 2026-11-27 delta reports", "for the 2026-12-11 delta reports"),
    (OLD_START, NEW_START),
    ('OUT = os.path.join(WS, "extract-hidden-status", "2026-11-27")', 'OUT = os.path.join(WS, "extract-hidden-status", "2026-12-11")'),
    ('OUT_SM = os.path.join(WS, "sample mask", "2026-11-27")', 'OUT_SM = os.path.join(WS, "sample mask", "2026-12-11")'),
    ("_scan-2026-11-27/README.md", "_scan-2026-12-11/README.md"),
    ('    os.path.join(WS, "extract-hidden-status", "2026-11-20", "sglang", "sglang-extract-hidden-states-delta-2026-11-20.json"),',
     '    os.path.join(WS, "extract-hidden-status", "2026-11-27", "sglang", "sglang-extract-hidden-states-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "extract-hidden-status", "2026-11-27", "vllm&vllm-ascend", "vllm-extract-hidden-states-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "extract-hidden-status", "2026-11-20", "sglang", "sglang-extract-hidden-states-delta-2026-11-20.json"),'),
    ('    os.path.join(WS, "sample mask", "2026-11-20", "sample-mask-delta-2026-11-20.json"),',
     '    os.path.join(WS, "sample mask", "2026-11-27", "sample-mask-delta-2026-11-27.json"),\n'
     '    os.path.join(WS, "sample mask", "2026-11-20", "sample-mask-delta-2026-11-20.json"),'),
    ('"sglang-extract-hidden-states-delta-2026-11-27"', '"sglang-extract-hidden-states-delta-2026-12-11"'),
    ('"sample-mask-delta-2026-11-27"', '"sample-mask-delta-2026-12-11"'),
    ('"vllm-extract-hidden-states-delta-2026-11-27"', '"vllm-extract-hidden-states-delta-2026-12-11"'),
])

for name in ("check.py", "check_links.py"):
    patch(name, [
        ('"2026-11-27", "sglang", "sglang-extract-hidden-states-delta-2026-11-27', '"2026-12-11", "sglang", "sglang-extract-hidden-states-delta-2026-12-11'),
        ('"2026-11-27", "vllm&vllm-ascend", "vllm-extract-hidden-states-delta-2026-11-27', '"2026-12-11", "vllm&vllm-ascend", "vllm-extract-hidden-states-delta-2026-12-11'),
        ('"2026-11-27", "sample-mask-delta-2026-11-27', '"2026-12-11", "sample-mask-delta-2026-12-11'),
    ])

patch("coverage.py", [("2026-11-27", "2026-12-11")])
