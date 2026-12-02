#!/usr/bin/env python3
"""Local test runner: run main.py on the 8 public examples and score them
with the same rule as the official checker (label must match; for a
change, onset within 4 days of the bracket around the reference onset)."""
import json
import math
import os
import subprocess
import sys

KIT = "/home/hatch/workspace/makefun/vibration-kit/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit"
MAIN = "/home/hatch/workspace/makefun/entries/vibration-trend-classifier/main.py"
TMP = "/tmp/vib-test"


def score(cid):
    os.makedirs(TMP, exist_ok=True)
    inp = f"{KIT}/examples/input/{cid}.in"
    ref = json.load(open(f"{KIT}/examples/reference/{cid}.out"))
    outp = f"{TMP}/{cid}.out"
    r = subprocess.run([sys.executable, MAIN, inp, outp],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return cid, "CRASH", r.stderr.strip()[-300:], ref, None
    got = json.load(open(outp))
    data = json.load(open(inp))
    ts = data["timestamps"]
    ok_label = got["label"] == ref["label"]
    ok_onset = True
    detail = ""
    if ref["onset_time"] is None:
        ok_onset = got["onset_time"] is None
    else:
        want = ref["onset_time"]
        lo = max([t for t in ts if t <= want], default=ts[0])
        hi = min([t for t in ts if t >= want], default=ts[-1])
        if got["onset_time"] is None:
            ok_onset = False
        else:
            ok_onset = lo - 4 - 1e-9 <= got["onset_time"] <= hi + 4 + 1e-9
        detail = f" bracket=[{lo:.2f},{hi:.2f}]"
    passed = ok_label and ok_onset
    return cid, ("PASS" if passed else "FAIL"), (
        f"got={got} ref={ref}{detail}"), ref, got


def main():
    total = 0
    passed = 0
    for i in range(1, 9):
        cid = f"dev-{i}"
        cid, status, msg, ref, got = score(cid)
        total += 1
        passed += status == "PASS"
        print(f"{cid}: {status}  {msg}")
    print(f"\n{passed}/{total} passed")


if __name__ == "__main__":
    main()
