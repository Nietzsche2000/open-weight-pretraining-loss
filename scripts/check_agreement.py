"""How closely do the three measurers agree where two of them scored the same checkpoint on the same 960 files?

Measurers: Marin contributors (data/sources/marin_issue_12173.csv), this work (data/scores/our_scores.csv) and the
Pre-training Index's per-document scores restricted to the 960 files (data/sources/pretraining_index_960.csv).

Run: python scripts/check_agreement.py
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    marin, ours, index = {}, {}, {}
    for r in read("data/sources/marin_issue_12173.csv"):
        repo = "open-athena/Marin-Mochi-535B-A23B" if r["label"].startswith("Mochi") else r["weights"]
        marin[repo] = (r["label"], float(r["mean_bpb"]))
    for r in read("data/scores/our_scores.csv"):
        ours[r["hf_repo"]] = (r["model"], float(r["mean_bpb"]))
    for r in read("data/sources/pretraining_index_960.csv"):
        index[r["hf_repo"]] = (r["model"], float(r["mean_bpb"]))

    cases = []
    for a_name, a, b_name, b in (("this work", ours, "Marin", marin), ("index", index, "Marin", marin),
                                 ("index", index, "this work", ours)):
        for repo in sorted(set(a) & set(b)):
            cases.append((a_name, b_name, a[repo][0], a[repo][1], b[repo][1]))
    print("%-10s %-10s %-28s %8s %8s %8s" % ("measurer", "against", "checkpoint", "value", "other", "diff"))
    worst = 0.0
    for a_name, b_name, model, x, y in cases:
        d = 100 * (x - y) / y
        worst = max(worst, abs(d))
        print("%-10s %-10s %-28s %8.4f %8.4f %+7.2f%%" % (a_name, b_name, model, x, y, d))
    print("%d cases; largest difference %.2f%%" % (len(cases), worst))


if __name__ == "__main__":
    main()
