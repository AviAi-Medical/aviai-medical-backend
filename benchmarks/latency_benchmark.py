#!/usr/bin/env python3
"""Summarise LLM and TTS latency from saved conversation JSON files.

Usage:
    python3 benchmarks/latency_benchmark.py SESSION.json [MORE.json ...] [-o REPORT.md]
"""
import argparse
import json
import math
import statistics as st

# Reply the app substitutes when the LLM returns nothing (agent/llm/service.py)
FALLBACK = "I'm sorry, could you please repeat your question?"


def percentile(values, p):
    """Percentile with linear interpolation."""
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary_row(name, values):
    stdev = st.stdev(values) if len(values) > 1 else 0.0
    cells = [st.mean(values), st.median(values), percentile(values, 90),
             min(values), max(values), stdev]
    return f"| {name} | " + " | ".join(f"{v:.2f}" for v in cells) + " |"


def build_report(paths):
    turns, models = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        models.add(f"{data.get('llm_provider')} / {data.get('model')}")
        turns += data["content"]
    if not turns:
        raise SystemExit("No turns found in the input files.")

    llm = [t["llm_time"] for t in turns]
    tts = [t["tts_time"] for t in turns]
    total = [a + b for a, b in zip(llm, tts)]
    chars = [len(t["response"]) for t in turns]
    failed = sum(t["response"] == FALLBACK for t in turns)

    out = [
        "# Latency benchmark",
        "",
        f"- Sessions: {len(paths)}",
        f"- Turns: {len(turns)}",
        f"- LLM: {', '.join(sorted(models))}",
        f"- Turns that used the fallback reply (empty LLM response): {failed} of {len(turns)}",
        "",
        "## Summary (seconds)",
        "",
        "| Stage | Mean | Median | P90 | Min | Max | Std dev |",
        "|---|---|---|---|---|---|---|",
        summary_row("LLM", llm),
        summary_row("TTS", tts),
        summary_row("LLM + TTS", total),
        "",
        f"LLM share of LLM + TTS time: {100 * sum(llm) / sum(total):.0f}%",
        f"TTS time per 100 reply characters: {100 * sum(tts) / sum(chars):.2f} s",
    ]
    if len(turns) > 2 and len(set(chars)) > 1:
        out.append(f"Correlation between reply length and TTS time: "
                   f"{st.correlation(chars, tts):.2f}")

    out += ["", "## Per turn", "",
            "| Turn | Reply chars | LLM (s) | TTS (s) | LLM + TTS (s) | Note |",
            "|---|---|---|---|---|---|"]
    for i, t in enumerate(turns, 1):
        note = "fallback" if t["response"] == FALLBACK else ""
        out.append(f"| {i} | {chars[i-1]} | {llm[i-1]:.2f} | {tts[i-1]:.2f} | "
                   f"{total[i-1]:.2f} | {note} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()
    report = build_report(args.files)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
    print(report)
