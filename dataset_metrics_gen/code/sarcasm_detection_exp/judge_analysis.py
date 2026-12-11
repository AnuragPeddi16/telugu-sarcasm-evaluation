# -*- coding: utf-8 -*-
"""Analyze gemini_judge.json: factorial detection accuracy per condition."""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

d = json.load(open("gemini_judge.json", encoding="utf-8"))
out = ["# Gemini-as-judge factorial detection (8 matched ORIGINAL pairs)\n",
       "Truth = rendering condition (sarcastic vs forced-neutral, same text).\n",
       "| Condition | acc | sar recall | neu recall |", "|---|---|---|---|"]
for cond in ("text", "audio", "both"):
    items = [v for k, v in d.items() if k.endswith(f":{cond}")]
    n = len(items)
    tp = sum(1 for v in items if v["pred"] and v["truth"])
    tn = sum(1 for v in items if not v["pred"] and not v["truth"])
    sar_n = sum(1 for v in items if v["truth"])
    neu_n = n - sar_n
    out.append(f"| {cond} | {(tp+tn)/n*100:.0f}% | {tp/sar_n*100:.0f}% ({tp}/{sar_n}) | "
               f"{tn/neu_n*100:.0f}% ({tn}/{neu_n}) |")

# per-pair flip analysis: audio verdict vs text verdict
out.append("\n## Per-pair verdicts\n")
out.append("| line | truth | text | audio | both |")
out.append("|---|---|---|---|---|")
flips = 0
for i in range(1, 9):
    for lab, truth in (("sarcastic", True), ("neutral_tone", False)):
        t = d.get(f"{lab}:{i}:text", {}).get("pred")
        a = d.get(f"{lab}:{i}:audio", {}).get("pred")
        b = d.get(f"{lab}:{i}:both", {}).get("pred")
        if t is not None and a is not None and t != a:
            flips += 1
        out.append(f"| {i} | {lab} | {t} | {a} | {b} |")
out.append(f"\nPairs where audio verdict != text verdict: **{flips}** "
           "(out of 16) -> how much Gemini's judgment changes when it hears prosody.")
with open("outputs/gemini_judge_analysis.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n".join(out))
