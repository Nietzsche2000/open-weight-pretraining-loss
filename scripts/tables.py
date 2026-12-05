"""Print every open-weight point of data/loss_points.csv as Markdown tables: on the line, hatched, rings, not drawn.

Run: python scripts/tables.py
"""
import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEASURER = (("Marin", "Marin"), ("this work", "this work"), ("Pre-training Index", "index"))


def measurer(source):
    return next(short for key, short in MEASURER if source.startswith(key))


def table(rows):
    out = ["| Released | Checkpoint | C++ | Python | Mean | Repository | Scored by |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| %s | %s | %.4f | %.4f | **%s** | `%s` | %s |" % (
            r["date_iso"], r["label"], float(r["cpp_bpb"]), float(r["python_bpb"]), r["loss"], r["hf_repo"],
            measurer(r["source"])))
    return "\n".join(out)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    with open(os.path.join(ROOT, "data/loss_points.csv"), encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["panel"] == "Open-weight"), key=lambda r: r["date_iso"])
    drawn = lambda r: r["series"] == "frontier" or r["tier"] == "frontier_model"
    print("### On the line: pretrain checkpoints with the lowest loss so far\n")
    print(table([r for r in rows if r["series"] == "frontier"]))
    print("\n### Other pretrain checkpoints of frontier models (hatched)\n")
    print(table([r for r in rows if r["series"] == "other" and drawn(r)]))
    print("\n### Frontier models released with post-trained weights only (hollow rings)\n")
    print(table([r for r in rows if r["series"] == "post" and drawn(r)]))
    print("\n### Scored on the same files, not drawn\n")
    kind = {"base": "pretrain", "base_doubt": "pretrain (in doubt)", "post": "post-trained"}
    out = ["| Released | Checkpoint | Weights | Mean | Repository | Scored by |", "|---|---|---|---|---|---|"]
    for r in rows:
        if not drawn(r):
            note = " (left off the figure)" if r["series"] == "removed" else ""
            out.append("| %s | %s%s | %s | %s | `%s` | %s |" % (
                r["date_iso"], r["label"], note, kind[r["checkpoint_kind"]], r["loss"], r["hf_repo"],
                measurer(r["source"])))
    print("\n".join(out))


if __name__ == "__main__":
    main()
