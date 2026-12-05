"""Scores on Marin's 960 files recomputed from the per-document data of Elie Bakouch's Pre-training Index.

The index page (https://eliebak.com/pretraining-index, data built 2026-11-26) embeds bits per byte for every
document of the October 2026 UncheatableEval set and 29 open models. Restricting its GitHub C++ and Python
documents to the 960 files Marin kept gives a third, independent reading on exactly the text of our panel:
a cross-check for Marin's and our own scores, and a value for checkpoints neither Marin nor we have scored.

The page is not redistributed here. Save a copy yourself and pass it with --page; the result of our run on the
copy saved on 4 Dec 2026 is committed as data/sources/pretraining_index_960.csv, so this step is optional. The page
may have changed since: compare your output with the committed file.

Output: data/sources/pretraining_index_960.csv
Run:    curl -L -o index_page.html https://eliebak.com/pretraining-index
        python scripts/build_index_scores.py --page index_page.html
"""
import argparse
import base64
import csv
import json
import os
import re
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data/sources/pretraining_index_960.csv")
URL = "https://eliebak.com/pretraining-index"

# zero-based rows of the 7,500-row October table that Marin screened out (issue 12173); C++ rows start at
# 4000 and Python rows at 6000, 500 each, in the table's order
EXCLUDE = [4001, 4004, 4022, 4031, 4033, 4044, 4047, 4051, 4085, 4098, 4101, 4115, 4124, 4163, 4166, 4185, 4188,
           4214, 4241, 4244, 4249, 4272, 4358, 4363, 4370, 4393, 4424, 4433, 4441, 4481,
           6097, 6126, 6132, 6166, 6262, 6269, 6324, 6375, 6481, 6493]
DROP = {"cpp": {r - 4000 for r in EXCLUDE if r < 5000}, "py": {r - 6000 for r in EXCLUDE if r >= 6000}}
SRC = {"unch-code/github_cpp": "cpp", "unch-code/github_python": "py"}


def payload(page):
    h = open(page, encoding="utf-8", errors="replace").read()
    start = re.search(r'<script id="data" type="application/json">', h).end()
    pos = start
    while True:
        end = h.find("</script>", pos)
        try:
            return json.loads(h[start:end])
        except Exception:
            pos = end + 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True, help="saved copy of " + URL)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    D = payload(a.page)
    dd = D["docs"]
    K, docs, src = len(dd["models"]), dd["docs"], dd["src"]
    raw = base64.b64decode(dd["bpb"])
    assert len(raw) == 2 * K * len(docs)

    def bpb(d, j):
        return struct.unpack_from("<H", raw, 2 * (d * K + j))[0] / 1e4

    idx = {"cpp": [], "py": []}
    for i, d in enumerate(docs):
        if src[d[0]] in SRC:
            idx[SRC[src[d[0]]]].append(i)
    assert len(idx["cpp"]) == 500 and len(idx["py"]) == 500, (len(idx["cpp"]), len(idx["py"]))
    assert len(DROP["cpp"]) == 30 and len(DROP["py"]) == 10

    meta = {m["id"]: m for m in D["models"]}
    rows = []
    for j, mid in enumerate(dd["models"]):
        m, out = meta[mid], {}
        for lang in ("cpp", "py"):
            nb = bits = n = 0
            for pos, i in enumerate(idx[lang]):
                if pos in DROP[lang]:
                    continue
                b = docs[i][4]
                nb += b
                bits += bpb(i, j) * b
                n += 1
            out[lang], out["n_" + lang] = bits / nb, n
        rows.append({
            "model": m["label"], "hf_repo": m["repo"], "checkpoint_kind": m["kind"], "released_index": m["released"],
            "params_total_B": m.get("total", ""), "cpp_bpb": round(out["cpp"], 4), "python_bpb": round(out["py"], 4),
            "mean_bpb": round((out["cpp"] + out["py"]) / 2, 4), "n_cpp_files": out["n_cpp"],
            "n_python_files": out["n_py"], "source_url": URL,
        })

    rows.sort(key=lambda r: r["mean_bpb"])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.relpath(a.out), len(rows), "models; files kept:", rows[0]["n_cpp_files"], "+",
          rows[0]["n_python_files"])
    print("compare with the other measurers: python scripts/check_agreement.py")


if __name__ == "__main__":
    main()
