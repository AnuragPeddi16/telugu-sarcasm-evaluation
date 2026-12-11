# -*- coding: utf-8 -*-
"""Summarize pass-1 parse logs: what markers did Gemini use per condition?"""
import glob
import json
import os
import sys
from collections import Counter

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # CWD-independent

out = open("outputs/pass1_summary.txt", "w", encoding="utf-8")
for cond in ("sarcastic", "exaggerated", "deadpan", "neutral_tone", "normal_rewrite"):
    files = sorted(glob.glob(f"turns/{cond}/*.json"))
    markers, marked_n, speakers = Counter(), 0, Counter()
    for fp in files:
        d = json.load(open(fp, encoding="utf-8"))
        m = d["meta"]
        marked_n += m["n_marked_turns"]
        for mk in m["markers_used"]:
            markers[mk] += 1
        for s in m["speakers"]:
            speakers[s] += 1
    out.write(f"\n=== {cond} ({len(files)} files, {marked_n} marked turns) ===\n")
    out.write(f"speakers: {dict(speakers)}\n")
    for mk, c in markers.most_common():
        out.write(f"  marker x{c}: {mk}\n")
    # show one example turn text with marker
    if files:
        d = json.load(open(files[0], encoding="utf-8"))
        for t in d["turns"]:
            out.write(f"  ex. {t.get('speaker')}: {str(t.get('text'))[:90]}\n")
out.close()
print("wrote outputs/pass1_summary.txt")
