"""Does the open-weight 'lowest loss so far' line depend on which of the 960 files are scored?

Uses the same candidates and the same rule as build_data.py (pretrain checkpoints in data/loss_points.csv, sorted
by release date then loss; a checkpoint is on the line when it beats every earlier one by more than MIN_STEP) and
recomputes the line on: C++ only, Python only, and 2,000 resamples of the files (C++ and Python files drawn
separately, with replacement).

Per-file scores come from our own runs (data/scores/per_file/*.json). A resampled score is the plotted value
times the ratio of the resampled to the full-set per-file score, so a checkpoint plotted at Marin's number but also
scored by us (DeepSeek V3.2 Exp Base) keeps Marin's level and takes its file-to-file variation from our run.
Checkpoints scored only by others have no per-file scores here, so they cannot be resampled; they are moved by the
noise shared by all models (see below), and their shares are approximate. With --index-page, per-file scores of
the checkpoints covered by the Pre-training Index are read from a saved copy of its page
(https://eliebak.com/pretraining-index), which leaves only Marin's Kimi K2 Base without per-file scores.

Output: data/line_robustness.csv and a printed summary.   Run: python scripts/check_line.py [--index-page FILE]
"""
import argparse
import base64
import csv
import glob
import json
import math
import os
import re
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POINTS = os.path.join(ROOT, "data/loss_points.csv")
PERFILE = os.path.join(ROOT, "data/scores/per_file")
OUT = os.path.join(ROOT, "data/line_robustness.csv")
N_BOOT = 2000
MIN_STEP = 0.0025            # same as build_data.py
LN2 = math.log(2)


def own_perfile():
    """hf_repo -> {row: (bytes, bits)} from our runs (the first start mode is the reported one)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(PERFILE, "*.json"))):
        d = json.load(open(path, encoding="utf-8"))
        mode = d["modes"][0]
        out[d["hf_repo"]] = {r["row"]: (r["n_bytes"], r["nll"][mode] / LN2) for r in d["per_file"]}
    return out


def index_perfile(page):
    """hf_repo (lower case) -> {row: (bytes, bits)} from the per-document scores embedded in the index page."""
    h = open(page, encoding="utf-8", errors="replace").read()
    start = re.search(r'<script id="data" type="application/json">', h).end()
    pos = start
    while True:
        end = h.find("</script>", pos)
        try:
            D = json.loads(h[start:end])
            break
        except Exception:
            pos = end + 9
    dd = D["docs"]
    K, docs, src = len(dd["models"]), dd["docs"], dd["src"]
    raw = base64.b64decode(dd["bpb"])
    meta = {m["id"]: m for m in D["models"]}
    first = {"unch-code/github_cpp": 4000, "unch-code/github_python": 6000}
    rows = []                                         # (document index, row id in the October table)
    seen = {k: 0 for k in first}
    for i, d in enumerate(docs):
        s = src[d[0]]
        if s in first:
            rows.append((i, first[s] + seen[s]))
            seen[s] += 1
    out = {}
    for j, mid in enumerate(dd["models"]):
        repo = meta[mid]["repo"].lower()
        out[repo] = {row: (docs[i][4], struct.unpack_from("<H", raw, 2 * (i * K + j))[0] / 1e4 * docs[i][4])
                     for i, row in rows}
    return out


def line(cands, score):
    """Names on the line: cands = [(date, name)], score = {name: value}."""
    best, on = float("inf"), []
    for date, name in sorted(cands, key=lambda c: (c[0], score[c[1]])):
        if score[name] < best * (1 - MIN_STEP):
            best = score[name]
            on.append(name)
    return on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-page", default="", help="saved copy of https://eliebak.com/pretraining-index")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    pts = [r for r in csv.DictReader(open(POINTS, encoding="utf-8"))
           if r["panel"] == "Open-weight" and r["checkpoint_kind"] == "base" and r["series"] != "removed"]
    own = own_perfile()
    idx = index_perfile(a.index_page) if a.index_page else {}
    kept = None
    models = []
    for r in pts:
        pf = own.get(r["hf_repo"]) or idx.get(r["hf_repo"].lower())
        src = "own run" if r["hf_repo"] in own else ("index" if pf else "aggregates only")
        same = (src == "own run" and r["source"].startswith("this work")) or \
               (src == "index" and r["source"].startswith("Pre-training Index"))
        if pf and not same:                           # level from another measurer, variation from these files
            src += " (plotted value is %s)" % ("Marin's" if r["source"].startswith("Marin") else "another measurer's")
        models.append(dict(name=r["label"], date=r["date_iso"], cpp=float(r["cpp_bpb"]), py=float(r["python_bpb"]),
                           mean=float(r["loss"]), pf=pf, src=src, same=same,
                           drawn=r["series"] == "frontier" or r["tier"] != ""))
        if src == "own run" and kept is None:
            kept = sorted(pf)                         # the 960 row ids
    cpp_rows = [x for x in kept if x < 6000]
    py_rows = [x for x in kept if x >= 6000]
    assert len(cpp_rows) == 470 and len(py_rows) == 490, (len(cpp_rows), len(py_rows))
    # per-file arrays, and a check that they reproduce the plotted values
    worst = 0.0
    for m in models:
        if not m["pf"]:
            continue
        for lang, rows_ in (("cpp", cpp_rows), ("py", py_rows)):
            m[lang + "_bytes"] = np.array([m["pf"][x][0] for x in rows_], float)
            m[lang + "_bits"] = np.array([m["pf"][x][1] for x in rows_], float)
        m["cpp_full"] = m["cpp_bits"].sum() / m["cpp_bytes"].sum()
        m["py_full"] = m["py_bits"].sum() / m["py_bytes"].sum()
        if m["same"]:
            worst = max(worst, abs((m["cpp_full"] + m["py_full"]) / 2 / m["mean"] - 1))
    cands = [(m["date"], m["name"]) for m in models]
    full = line(cands, {m["name"]: m["mean"] for m in models})
    on_cpp = line(cands, {m["name"]: m["cpp"] for m in models})
    on_py = line(cands, {m["name"]: m["py"] for m in models})

    rng = np.random.default_rng(20261204)
    count = {m["name"]: 0 for m in models}
    same = 0
    for _ in range(N_BOOT):
        ic = rng.integers(0, len(cpp_rows), len(cpp_rows))
        ip = rng.integers(0, len(py_rows), len(py_rows))
        score, rc, rp = {}, [], []
        for m in models:
            if m["pf"]:
                kc = m["cpp_bits"][ic].sum() / m["cpp_bytes"][ic].sum() / m["cpp_full"]
                kp = m["py_bits"][ip].sum() / m["py_bytes"][ip].sum() / m["py_full"]
                score[m["name"]] = (m["cpp"] * kc + m["py"] * kp) / 2      # plotted level, resampled variation
                rc.append(kc)
                rp.append(kp)
        # A checkpoint with aggregates only cannot be resampled. Holding it fixed while its neighbours move would
        # overstate how often it changes places, because most of the resampling noise is shared by all models
        # (some files are harder for everyone). So it is moved by that shared factor: the mean ratio of resampled
        # to full-set score over the checkpoints that do have per-file scores.
        fc, fp_ = float(np.mean(rc)), float(np.mean(rp))
        for m in models:
            if not m["pf"]:
                score[m["name"]] = (m["cpp"] * fc + m["py"] * fp_) / 2
        on = line(cands, score)
        same += on == full
        for n in on:
            count[n] += 1

    key = "share_of_%d_resamples_on_line" % N_BOOT
    rows = []
    for m in sorted(models, key=lambda m: (m["date"], m["mean"])):
        rows.append({
            "model": m["name"], "released": m["date"], "mean_bpb": "%.4f" % m["mean"],
            "on_line": m["name"] in full, "on_line_cpp_only": m["name"] in on_cpp,
            "on_line_python_only": m["name"] in on_py, key: "%.3f" % (count[m["name"]] / N_BOOT),
            "per_file_scores": m["src"], "drawn_on_figure": m["drawn"],
        })
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.relpath(a.out), "| %d pretrain checkpoints, %d with per-file scores; per-file sums "
          "reproduce the plotted means within %.2f%% where both come from the same run" % (
              len(models), sum(1 for m in models if m["pf"]), 100 * worst))
    print("line on the mean:   ", " > ".join(full))
    print("line on C++ only:   ", " > ".join(on_cpp))
    print("line on Python only:", " > ".join(on_py))
    print("identical line in %.1f%% of %d resamples" % (100 * same / N_BOOT, N_BOOT))
    for r in rows:
        if r["on_line"] or float(r[key]) > 0:
            print("   %-26s %s  %s  on line: %-5s  C++ %-5s  Python %-5s  resamples %s  (%s)" % (
                r["model"], r["released"], r["mean_bpb"], r["on_line"], r["on_line_cpp_only"],
                r["on_line_python_only"], r[key], r["per_file_scores"]))


if __name__ == "__main__":
    main()
