#!/usr/bin/env python3
"""Compare results of score_checkpoint.py with reference numbers, in aggregate and file by file.

    python compare_results.py                      # the validation table, from validation/models.json
    python compare_results.py --models my.json     # another list with the same layout

The list is a JSON array with one entry per model. This script reads:
  name                the result of score_checkpoint.py is <name>.json in the folder of the list
  reference_per_file  optional: a result with the same per-file layout to compare with (path relative to the list)
  published           optional: {label: {"cpp_bpb": ..., "python_bpb": ..., "mean_bpb": ...}}, numbers shown beside
validate_on_modal.py reads repo, revision, gpu and scorer_args from the same entries.

The per-file results published in data/scores/per_file hold NLL rounded to 4 decimals, so against them a per-file
difference of up to 0.00005 nats is rounding and nothing else.
"""

import argparse
import json
import math
from pathlib import Path

DEFAULT_MODELS = Path(__file__).parent / "validation" / "models.json"


def bits_per_byte(per_file, mode):
    """[C++, Python, mean]: per language, sum of NLL in nats / (ln 2 x sum of bytes); then the plain mean."""
    values = []
    for category in ("github_cpp", "github_python"):
        rows = [r for r in per_file if r["cat"] == category]
        values.append(sum(r["nll"][mode] for r in rows) / (math.log(2) * sum(r["n_bytes"] for r in rows)))
    return values + [sum(values) / 2]


def per_file_differences(result, reference, mode):
    """Largest absolute and relative difference in per-file NLL between two results."""
    ours = {r["row"]: r for r in result["per_file"]}
    theirs = {r["row"]: r for r in reference["per_file"]}
    rows = sorted(set(ours) & set(theirs))
    gaps = [abs(ours[row]["nll"][mode] - theirs[row]["nll"][mode]) for row in rows]
    return {
        "files": len(rows),
        "files_on_one_side_only": len(set(ours) ^ set(theirs)),
        "same_token_count": sum(1 for row in rows if ours[row]["n_tok"] == theirs[row]["n_tok"]),
        "same_byte_count": sum(1 for row in rows if ours[row]["n_bytes"] == theirs[row]["n_bytes"]),
        "equal_to_4_decimals": sum(1 for row in rows
                                   if round(ours[row]["nll"][mode], 4) == round(theirs[row]["nll"][mode], 4)),
        "max_abs": max(gaps),
        "max_rel": max(gap / theirs[row]["nll"][mode] for gap, row in zip(gaps, rows)),
    }


def print_table(models_path=DEFAULT_MODELS):
    models_path = Path(models_path)
    row = lambda *cells: print("  {:<34}{:>10}{:>10}{:>10}   {}".format(*cells).rstrip())
    print("Bits per byte. The last column is the largest of the three differences from the standalone scorer.")
    for entry in json.loads(models_path.read_text()):
        result_path = models_path.parent / f"{entry['name']}.json"
        if not result_path.exists():
            print(f"\n{entry['name']}: no result ({result_path.name} is missing)")
            continue
        result = json.loads(result_path.read_text())
        mode = result["modes"][0]
        ours = bits_per_byte(result["per_file"], mode)
        gap = lambda values: f"{max(abs(a - b) for a, b in zip(ours, values)):.6f}"

        print(f"\n{entry['name']}: {result['hf_repo']} at {result['revision'][:12]}, start token "
              f"{result['start_token']}, chunks of {result['chunk']} tokens, "
              f"{result['summary']['docs_chunked']} files chunked, {', '.join(result['gpus'])}")
        row("", "C++", "Python", "mean", "largest difference")
        row("standalone scorer", *(f"{v:.6f}" for v in ours), "")
        reference = None
        if entry.get("reference_per_file"):
            reference = json.loads((models_path.parent / entry["reference_per_file"]).read_text())
            theirs = bits_per_byte(reference["per_file"], mode)
            row("reference run, per-file values", *(f"{v:.6f}" for v in theirs), gap(theirs))
        for label, numbers in entry.get("published", {}).items():
            values = [numbers["cpp_bpb"], numbers["python_bpb"], numbers["mean_bpb"]]
            row(label, *(f"{v:.6f}" for v in values), gap(values))
        if reference:
            d = per_file_differences(result, reference, mode)
            print(f"  per file: {d['files']} files compared ({d['files_on_one_side_only']} on one side only), "
                  f"{d['same_token_count']} with the same token count, {d['same_byte_count']} with the same "
                  f"byte count,\n            {d['equal_to_4_decimals']} with the same NLL to 4 decimals; largest "
                  f"NLL difference {d['max_abs']:.6f} nats, largest relative difference {d['max_rel']:.1e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=str(DEFAULT_MODELS),
                        help="list of models (default: validation/models.json)")
    print_table(parser.parse_args().models)
