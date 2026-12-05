"""Which open-weight models count as frontier models?

A model is a frontier model if, at its release, it held or came within MARGIN points of the highest Epoch
Capabilities Index among open-weight models released up to then (data/sources/epoch_eci_open_weight.csv, Epoch AI,
as downloaded on 4 Dec 2026). The index scores released (post-trained) models; the pretrain checkpoint of each
model, where one is public, is matched by hand in FRONTIER_BASE / FRONTIER_POST of build_data.py.

Run: python scripts/frontier_models.py
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = 3.0
START = "2023-06"           # the open-weight series of the figure starts in 2022; Epoch's open-weight scores in 2023


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    with open(os.path.join(ROOT, "data/sources/epoch_eci_open_weight.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eci"]]
    rows.sort(key=lambda r: (r["release_date"], -float(r["eci"])))
    best = float("-inf")
    print("%-10s  %-42s %6s  %s" % ("released", "model", "ECI", "against the best open-weight model before it"))
    for r in rows:
        e = float(r["eci"])
        if r["release_date"] >= START:
            if e >= best:
                print("%-10s  %-42s %6.1f  new best (was %.1f)" % (r["release_date"], r["model"][:42], e, best))
            elif e >= best - MARGIN:
                print("%-10s  %-42s %6.1f  within %.0f points (best %.1f)" % (r["release_date"], r["model"][:42], e, MARGIN, best))
        best = max(best, e)


if __name__ == "__main__":
    main()
