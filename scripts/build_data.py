"""Assemble the points of the three-panel figure into data/loss_points.csv.

Inputs (all in this repository):
  data/sources/anthropic_figure1.csv     Figure 1 of Anthropic's article: the Anthropic and OpenAI panels
  data/sources/marin_issue_12173.csv     Marin's October scores of 16 open-weight checkpoints on the 960 files
  data/scores/our_scores.csv             our own scores, same files and protocol (see scoring/)
  data/sources/pretraining_index_960.csv scores recomputed on the same 960 files from the per-document data of
                                         Elie Bakouch's Pre-training Index (scripts/build_index_scores.py)
Output:
  data/loss_points.csv                   one row per point, with its source

Run:  python scripts/build_data.py
"""
import csv
import datetime as dt
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABS_FIG = os.path.join(ROOT, "data/sources/anthropic_figure1.csv")
MARIN_CSV = os.path.join(ROOT, "data/sources/marin_issue_12173.csv")
OUR_CSV = os.path.join(ROOT, "data/scores/our_scores.csv")
INDEX_CSV = os.path.join(ROOT, "data/sources/pretraining_index_960.csv")
OUT = os.path.join(ROOT, "data/loss_points.csv")

ARTICLE_URL = "https://www.anthropic.com/research/measuring-capabilities-pacing-frontier"
OPENAI_URL = "https://openai.com/index/perplexity-and-intelligence/"
MARIN_URL = "https://github.com/marin-community/marin/issues/12173#issuecomment-7123635238"

# ---- which checkpoints are pretrain checkpoints ---------------------------------------------------------------
# "Base"-named checkpoints whose model cards describe training beyond pretraining (continued or mid-training)
NOT_PURE_PRETRAIN = {
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16",
    "stepfun-ai/Step-3.5-Flash-Base-Midtrain",
}
# Our score table flags DeepSeek V3.1 Base as doubtful only because its model card says nothing about the training
# stage. Its developer names it Base and Aether's table lists it as a pretrained base, so it is drawn as one
# (it is above the line either way).
BASE_BY_NAME = {"deepseek-ai/DeepSeek-V3.1-Base"}
# Checkpoint kind of each Marin-scored model: "base" = pretrained weights, "post" = post-trained weights (no base
# checkpoint released). Sources: Microsoft's MAI-2 report (Kimi K3, Qwen3.8, MiMo are post-trained), Thinking
# Machines' Inkling 2 Small post (GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, Kimi K3.1 Pro need "base-recovered"
# estimates; the released Inkling weights are post-trained), Marin issue 12173 (Beam 1.0 is instruction-tuned;
# Mochi, Gemma 4 31B, DeepSeek V4 Pro Base, Kimi K2 Base, DeepSeek V3.2 Exp Base are base).
MARIN_KIND = {
    "Kimi K2 Base": "base",
    "DeepSeek V3.2 Exp Base": "base",
    "Gemma 4 31B": "base",
    "DeepSeek V4 Pro Base": "base",
    "DeepSeek V4 Pro": "post",
    "Kimi K3": "post",
    "Qwen3.8 2.4T": "post",
    "GLM-5.3 Flash": "post",
    "GLM-5.3": "post",
    "MiMo V2.6 Pro RL": "post",
    "Beam 1.0": "post",
    "DeepSeek V4.1 Flash 1017": "post",
    "Kimi K3.1 Pro": "post",
    "Inkling 2 Small": "post",
    "Mochi · 393,491": "base",
    "Inkling 2 Mini": "post",
}
MARIN_DISPLAY = {"Mochi · 393,491": "Mochi", "MiMo V2.6 Pro RL": "MiMo V2.6 Pro"}

# ---- which models are drawn -----------------------------------------------------------------------------------
# The panel shows frontier models: those that held, or came within 3 points of, the highest Epoch Capabilities
# Index among open-weight models at their release (data/sources/epoch_eci_open_weight.csv; list them with
# scripts/frontier_models.py). The match from a model to its pretrain checkpoint is made by hand below.
# GLM-4.5 has no Epoch score; its base is kept as the only public pretrain checkpoint of the GLM line
# (GLM-4.7, five months later, scored within 3 points of the best open model).
# A pretrain checkpoint stands for the model it was released with: Qwen2.5 32B and Llama 3.1 70B are not drawn
# although later frontier models (QwQ-32B, Llama 3.3 70B) were built on them.
# Pretrain checkpoints of frontier models (repository base names, lower case):
FRONTIER_BASE = {
    "llama-2-70b-hf", "mixtral-8x7b-v0.1", "mixtral-8x22b-v0.1", "meta-llama-3-70b", "deepseek-v2", "qwen2-72b",
    "meta-llama-3.1-405b", "qwen2.5-72b", "deepseek-v3-base", "qwen3-14b-base", "kimi-k2-base",
    "deepseek-v3.1-base", "deepseek-v3.2-exp-base", "glm-4.5-base", "deepseek-v4-pro-base",
}
# Frontier models released with post-trained weights only (no pretrain checkpoint is public):
FRONTIER_POST = {
    "moonshotai/Kimi-K3", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "moonshotai/Kimi-K3.1-Pro", "zai-org/GLM-5.3",
    "meta-models/Muse-Spark-Open-816B-A42B",
    # too new for an Epoch score (Inkling 2 Small) or a few points under the frontier (Beam)
    "thinkingmachines/Inkling-2-Small", "reflection/Beam-1.0-501B-A23B",
}
# Left off the figure by the author's decision: ERNIE 5.5 Flash Base (0.2589 on the index's per-file data, not
# scored by us) would be the last point of the line, but its lead over DeepSeek V4 Pro Base comes almost entirely
# from the Python files (9.4% lower there, 0.4% on C++). It stays in loss_points.csv with series "removed" and is
# never drawn and never on the line. Repository prefixes:
OFF_FIGURE = ("baidu/ERNIE-5.5-Flash",)

# ---- dates ----------------------------------------------------------------------------------------------------
# DeepSeek V4 Flash Base shipped in the same release as V4 Pro Base; date both as Marin dates the latter.
# Muse Spark Open: the index gives the day the repository was created (15 Sep 2026); the weights were announced
# and opened on 15 Oct 2026 (release date in Epoch's model table).
DATE_OVERRIDE = {"deepseek-ai/DeepSeek-V4-Flash-Base": "2026-04-24",
                 "meta-models/Muse-Spark-Open-816B-A42B": "2026-10-15"}

# A new low has to beat the previous one by more than this. Scores of the same checkpoint by different measurers
# usually differ by less (scripts/check_agreement.py), so a 0.1% difference between two checkpoints is not a step.
# It is a minimum step, not an error bar: one checkpoint differs by 0.9% between Marin's run and ours.
MIN_STEP = 0.0025

UNIT = "bits per byte, mean of C++ and Python, 960 screened UncheatableEval files of Oct 2026"


def decimal_year(iso):
    d = dt.date.fromisoformat(iso)
    start = dt.date(d.year, 1, 1)
    days = (dt.date(d.year + 1, 1, 1) - start).days
    return d.year + (d - start).days / days


def iso_from_decimal(x):
    year = int(x)
    start = dt.date(year, 1, 1)
    days = (dt.date(year + 1, 1, 1) - start).days
    return (start + dt.timedelta(days=round((x - year) * days))).isoformat()


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = []

    # --- Anthropic and OpenAI panels: the article's own Figure 1 data
    series_map = {
        ("Anthropic", "Released, lowest loss so far"): "frontier",
        ("Anthropic", "Other released models"): "other",
        ("Anthropic", "Internal models"): "internal",
        ("OpenAI", "Released models"): "frontier",
        ("OpenAI", "Unreleased internal model"): "internal",
    }
    for r in read(LABS_FIG):
        panel = r["panel"].split(" - ")[0]
        x = float(r["x"])
        rows.append({
            "panel": panel,
            "series": series_map[(panel, r["series"])],
            "label": r["label"],
            "date_decimal": f"{x:.3f}",
            "date_iso": iso_from_decimal(x),
            "loss": r["y"],
            "unit": "loss on %s's codebase (unit not stated)" % panel,
            "checkpoint_kind": "base",
            "cpp_bpb": "", "python_bpb": "",
            "source": "Anthropic, Figure 1 (4 Dec 2026)" if panel == "Anthropic"
                      else "OpenAI (22 Nov 2026), as reproduced in Anthropic's Figure 1",
            "source_url": ARTICLE_URL if panel == "Anthropic" else OPENAI_URL,
            "hf_repo": "",
        })

    # --- Open-weight panel: Marin's October measurements (960 screened C++/Python files, bits per byte)
    marin = read(MARIN_CSV)
    assert len(marin) == 16, len(marin)
    open_rows = []
    for m in marin:
        label = m["label"]
        iso = m["release_date"]
        open_rows.append({
            "panel": "Open-weight",
            "series": "",
            "label": MARIN_DISPLAY.get(label, label),
            "date_decimal": f"{decimal_year(iso):.3f}",
            "date_iso": iso,
            "loss": f'{float(m["mean_bpb"]):.4f}',
            "unit": UNIT,
            "checkpoint_kind": MARIN_KIND[label],
            "cpp_bpb": f'{float(m["cpp_bpb"]):.4f}', "python_bpb": f'{float(m["python_bpb"]):.4f}',
            "source": "Marin project, issue 12173 (24 Nov 2026)",
            "source_url": MARIN_URL,
            # Marin lists its own model by storage path; use the public repository so other sources match it
            "hf_repo": ("open-athena/Marin-Mochi-535B-A23B" if label.startswith("Mochi") else m["weights"]),
        })

    # --- our own scores of base checkpoints (same files, same protocol)
    marin_repos = {r["hf_repo"] for r in open_rows}
    for r in read(OUR_CSV):
        # a model Marin already scored is a validation run of our scorer, not a new point
        if not r.get("mean_bpb") or r.get("marin_cpp_bpb") or r["hf_repo"] in marin_repos:
            continue
        iso = r["release_date"][:10]
        # "base (doubt, see evidence)": called a pretrain checkpoint by its developer, but the model card
        # describes synthetic instruction data or a mid-training stage; kept off the line
        kind = r.get("checkpoint_kind", "base") or "base"
        kind = "base" if kind == "base" else ("base_doubt" if kind.startswith("base") else "post")
        source = "this work (scored on Modal with Marin's protocol)"
        if r["hf_repo"] in BASE_BY_NAME:
            kind = "base"
            source += "; pretrain checkpoint by its name, the model card does not describe the training stage"
        open_rows.append({
            "panel": "Open-weight",
            "series": "",
            "label": r["model"],
            "date_decimal": f"{decimal_year(iso):.3f}",
            "date_iso": iso,
            "loss": f'{float(r["mean_bpb"]):.4f}',
            "unit": UNIT,
            "checkpoint_kind": kind,
            "cpp_bpb": r.get("cpp_bpb", ""), "python_bpb": r.get("python_bpb", ""),
            "source": source,
            "source_url": "",
            "hf_repo": r["hf_repo"],
        })

    # --- checkpoints scored by neither Marin nor us: the Pre-training Index's per-file data restricted to the same
    # 960 files (it agrees with Marin and with our scores within 0.25% on the checkpoints they share)
    have = {r["hf_repo"] for r in open_rows}
    for r in read(INDEX_CSV):
        is_post_frontier = r["checkpoint_kind"] == "post" and r["hf_repo"] in FRONTIER_POST
        if r["hf_repo"] in have or r["hf_repo"] in NOT_PURE_PRETRAIN:
            continue
        if r["checkpoint_kind"] != "base" and not is_post_frontier:
            continue
        iso = DATE_OVERRIDE.get(r["hf_repo"], r["released_index"])
        open_rows.append({
            "panel": "Open-weight",
            "series": "",
            "label": r["model"],
            "date_decimal": f"{decimal_year(iso):.3f}",
            "date_iso": iso,
            "loss": f'{float(r["mean_bpb"]):.4f}',
            "unit": UNIT,
            "checkpoint_kind": r["checkpoint_kind"],
            "cpp_bpb": r["cpp_bpb"], "python_bpb": r["python_bpb"],
            "source": "Pre-training Index per-file scores (E. Bakouch), same 960 files",
            "source_url": r["source_url"],
            "hf_repo": r["hf_repo"],
        })

    # Only pretrain (base) checkpoints form the series, as in the two lab panels. Post-trained weights are kept as
    # context ("post") and never enter the line. frontier = lowest loss so far by release date.
    open_rows.sort(key=lambda r: (float(r["date_decimal"]), float(r["loss"])))
    best = float("inf")
    for r in open_rows:
        v = float(r["loss"])
        if r["hf_repo"].startswith(OFF_FIGURE):
            r["series"] = "removed"
        elif r["checkpoint_kind"] == "post":
            r["series"] = "post"
        elif r["checkpoint_kind"] == "base" and v < best * (1 - MIN_STEP):
            r["series"] = "frontier"
            best = v
        else:
            r["series"] = "other"
    for r in open_rows:
        base_name = r["hf_repo"].split("/")[-1].lower()
        r["tier"] = "frontier_model" if (base_name in FRONTIER_BASE or r["hf_repo"] in FRONTIER_POST) else ""
        if r["series"] == "removed":
            r["tier"] = ""
    rows.extend(open_rows)

    fields = ["panel", "series", "tier", "label", "date_iso", "date_decimal", "loss", "unit", "checkpoint_kind",
              "cpp_bpb", "python_bpb", "hf_repo", "source", "source_url"]
    for r in rows:
        r.setdefault("tier", "")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[(r["panel"], r["series"])] = by.get((r["panel"], r["series"]), 0) + 1
    print("wrote", os.path.relpath(OUT, ROOT), "rows:", len(rows))
    for k in sorted(by):
        print("  ", k, by[k])
    print("open-weight line (pretrain checkpoints only):")
    for r in open_rows:
        if r["series"] == "frontier":
            print("   %s  %-24s %s" % (r["date_iso"], r["label"], r["loss"]))
    print("frontier-model checkpoints off the line:", ", ".join(
        "%s %s (%s)" % (r["label"], r["loss"], r["series"]) for r in open_rows
        if r["tier"] and r["series"] != "frontier"))


if __name__ == "__main__":
    main()
