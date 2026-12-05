# Pretraining loss of open-weight models over time

![Three panels of loss against date on log scales: Anthropic's models on Anthropic's codebase, OpenAI's models on OpenAI's codebase, and open-weight models on public code](figure/loss_over_time_3panel.png)

On 4 December 2026 Anthropic published [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier). Its first figure, *Pretraining loss over time*, shows the loss of Anthropic's and OpenAI's models on each lab's own codebase. This repository adds a third panel for **open-weight models**, with everything needed to reproduce it.

- The first two panels are redrawn from the data published with the article.
- The third panel is new. Each point is one open-weight checkpoint scored on 960 public C++ and Python files pushed to GitHub in October 2026 (the first 5 KB or so of each). The value is bits per byte, the mean of the two languages.

This is not a publication of Anthropic, OpenAI or any model developer.

## What the third panel shows

The line joins the pretrain (base) checkpoints that had the lowest loss, among the pretrain checkpoints scored here, at their release.

<!-- line-table:start -->
The line falls 46%, from 0.513 to 0.275 bits per byte, between February 2022 and April 2026; from Llama 2 70B in July 2023 it falls 27%.

| Released | Pretrain checkpoint | Loss (bits per byte) | Scored by |
|---|---|---|---|
| 2022-02-09 | GPT-NeoX-20B | 0.5131 | this work |
| 2023-07-18 | Llama 2 70B | 0.3755 | this work |
| 2023-11-29 | DeepSeek LLM 67B Base | 0.3660 | this work |
| 2023-12-11 | Mixtral 8x7B | 0.3639 | this work |
| 2024-04-17 | Mixtral 8x22B | 0.3443 | this work |
| 2024-04-18 | Llama 3 70B | 0.3350 | this work |
| 2024-07-23 | Llama 3.1 405B | 0.3166 | this work |
| 2024-12-26 | DeepSeek V3 Base | 0.2993 | this work |
| 2025-07-11 | Kimi K2 Base | 0.2934 | Marin |
| 2025-07-28 | GLM-4.5 Base | 0.2918 | this work |
| 2026-04-24 | DeepSeek V4 Pro Base | 0.2752 | Marin |

Hatched on the figure: DeepSeek V2, Qwen2 72B, Qwen2.5 72B, Qwen3 14B Base, DeepSeek V3.1 Base and DeepSeek V3.2 Exp Base. Rings: Kimi K3, GLM-5.3, Muse Spark Open, Beam 1.0, DeepSeek V4.1 Flash 1017, Kimi K3.1 Pro and Inkling 2 Small. On the figure DeepSeek V2 is almost hidden behind Mixtral 8x22B.
<!-- line-table:end -->

Also drawn, never on the line:

- **Hatched markers:** other pretrain checkpoints of frontier models.
- **Hollow rings:** models whose developers released post-trained weights only, where someone has scored those weights on these files (all from the second half of 2026). These are not pretraining losses. `figure/loss_over_time_3panel_strict.png` is the same figure without the rings.

Every point, with its C++ and Python values, repository and source, is in `data/loss_points.csv`. `python scripts/tables.py` prints them as tables, including the checkpoints that were scored but are not drawn.

## Before reading much into it

<!-- caveats:start -->
1. **Heights and slopes cannot be compared between panels.** Each lab measures on its own private code, in its own unit; the third panel is public code in bits per byte. As far as we know, no open-weight checkpoint has a published score on Anthropic's or OpenAI's text.
2. **"Lowest so far" is among 38 pretrain checkpoints** (32 scored here, 5 by Marin, 1 from the Pre-training Index). Not scored, and each could be on the line: Falcon 180B (gated; the account we used had not accepted its terms), Mistral Large 3 Base (December 2025) and MiMo V2.5 Pro Base (April 2026), which our setup could not load. The first LLaMA of February 2023 has no official public weights. Code-specialised checkpoints (Code Llama, DeepSeek Coder) are left out on purpose: the text is code.
3. **The line ends in April 2026, and one later checkpoint is left off on purpose.** ERNIE 5.5 Flash Base (released 2026-10-21) scores 0.2589 on the Pre-training Index's per-file data and would be the last point of the line. It is not drawn, by the author's decision: it was not scored by us, and its lead over DeepSeek V4 Pro Base comes almost entirely from the Python files (about 9% lower there; 0.3% on C++, which is within the noise). It is in `data/loss_points.csv` with series `removed`; delete it from `OFF_FIGURE` in `scripts/build_data.py` to draw it.
4. **Small steps are not robust.** The steps of 2% or less are DeepSeek LLM 67B Base to Mixtral 8x7B (0.57%), DeepSeek V3 Base to Kimi K2 Base (2.0%) and Kimi K2 Base to GLM-4.5 Base (0.55%). On C++ alone the line loses Kimi K2 Base. On Python alone the line loses GLM-4.5 Base and gains Nemotron 3 Super Base and Nemotron 3 Ultra Base. Every point on the line stays on it in at least 78% of 2,000 resamples of the files (the lowest is GLM-4.5 Base); Kimi K2 Base and DeepSeek V4 Pro Base have no per-file scores here and are assumed to move with the average checkpoint. Off the line, Nemotron 3 Ultra Base joins it in 15% of resamples (20% when the Pre-training Index's per-file scores are used as well). (`python scripts/check_line.py`, results in `data/line_robustness.csv`.)
5. **Most points have a single measurer, and measurers do not always agree.** Three measurers (Marin contributors, the Pre-training Index and this work) agree within 0.22% in 20 of 21 comparisons, on 19 checkpoints (`python scripts/check_agreement.py`). The exception is DeepSeek V3.2 Exp Base, where our run reads 0.9% below Marin's (0.3054 against 0.3081; C++ 0.1% lower, Python 1.3% lower), and we did not find the cause. Of the points drawn, only DeepSeek V4 Pro Base, DeepSeek V3.2 Exp Base, Kimi K3, Beam 1.0, DeepSeek V4.1 Flash 1017, Kimi K3.1 Pro and Inkling 2 Small were scored by more than one of them. A checkpoint joins the line only if it beats the previous low by more than 0.25%; that is a minimum step, not the uncertainty of a point. The step from Kimi K2 Base (Marin's number) to GLM-4.5 Base (ours) is smaller than that disagreement, so the order of these two is not established.
6. **The start token matters for some models.** We put the tokenizer's beginning-of-sequence token (BOS) in front of each file, or its end-of-sequence token (EOS) when it declares no BOS. With a newline start instead, Nemotron 3 Nano Base scores 7.0% lower, Qwen3 14B Base (on the figure) scores 5.0% lower, DeepSeek V4 Flash Base scores 1.3% higher and Nemotron 3 Ultra Base scores 1.1% lower, and Jamba v0.1 and Laguna M.1 base break without the BOS. For the other 16 checkpoints with a second reading the change is under 0.7% (`alt_*` columns of `data/scores/our_scores.csv`). 13 checkpoints, among them 7 of the 9 line points scored here, have one reading only. GLM-4.5 Base is scored with GLM's official start prefix `[gMASK]<sop>`, the start Marin uses for GLM-5.3; with EOS it reads 0.2908.
7. **The text is public and recent.** The files are one file from each of many repositories created in October 2026, cut to about 5 KB by the dataset. Marin removed 40 of the 1,000: 21 that matched a 16.6-billion-token sample of its own model's training data and 19 vendored, generated or near-duplicate files. Nobody has screened them against another model's training data. A checkpoint released after October 2026 could have been trained on them, and code in new repositories is often written with AI assistance, which may favour newer models.
8. **Two old models have a 2,048-token context** (GPT-NeoX-20B, OPT 66B). Their files are cut into 2,047-token chunks that restart without context, which overstates their loss a little.
9. **Which models are drawn is a choice.** "Frontier model" here means a model that held, or came within 3 points of, the highest Epoch Capabilities Index among open-weight models at its release (`python scripts/frontier_models.py`); any checkpoint on the line is drawn as well. A pretrain checkpoint stands for the model it was released with. Many frontier models have no public pretrain checkpoint and cannot be on the line; rings exist only where someone scored the released weights on these files. Three exceptions to the rule are the author's choice: Beam 1.0 (7.6 points under the best open model) and Inkling 2 Small (no Epoch score yet) among the rings, and GLM-4.5 Base (no Epoch score; it is on the line in any case).
10. **Notes on single checkpoints.** DeepSeek V3.1 Base continues the DeepSeek V3 Base run with a longer context-extension phase, and V3.2 Exp Base is V3.1 with sparse attention added (DeepSeek's model cards); they are not new pretraining runs. V3 Base scores lower than both here and in the table at github.com/astOwOlfo/perplexity_and_benchmarks_public, while Amazon's private code has V3.1 ahead. Kimi K2 Base is called the foundation model by its developer, whose report says the pre-training corpus includes text rephrased by a language model. Llama 2 70B, Llama 3 70B and Llama 3.1 70B were read from mirrors whose weight files have the same SHA-256 as Meta's gated repositories; Llama 3.1 405B from Meta's own. Llama 2 70B, Yi 34B and Jamba v0.1 are tokenised with their own sentencepiece models, because the tokenizer that transformers builds for them differs (see `scoring/README.md`).
<!-- caveats:end -->

## Reproduce the figure

Python 3.12 or newer (tested with 3.14); no GPU, and no network access after installing.

```bash
git clone https://github.com/Nietzsche2000/open-weight-pretraining-loss.git
cd open-weight-pretraining-loss
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make
```

`make` runs, in order:

| Command | What it does |
|---|---|
| `python scripts/build_data.py` | assembles every point into `data/loss_points.csv` and decides which are on the line |
| `python scripts/plot_loss_panels.py` | draws `figure/loss_over_time_3panel.{png,pdf,svg}` |
| `python scripts/plot_loss_panels.py --post hide --out figure/loss_over_time_3panel_strict` | the version without post-trained models |
| `python scripts/check_line.py` | recomputes the line on C++ only, Python only and 2,000 resamples of the files |
| `python scripts/check_agreement.py` | compares the three measurers on the checkpoints they share |

`make verify` runs the same steps and fails if any committed data or figure file changes. With the pinned versions in `requirements.txt` the output is byte-identical to the committed files; with other versions of matplotlib the picture is the same but the bytes may differ.

## Reproduce the scores

Scoring a checkpoint needs GPUs. `scoring/` holds:

- `score_checkpoint.py`: a single-file scorer for one Hugging Face repository at a pinned revision. It downloads the dataset, builds the 960-file subset, checks the tokenizer and prints the three numbers.
- `validate_on_modal.py`: runs that scorer on rented GPUs through [Modal](https://modal.com) and compares with reference numbers.
- `modal_app/`: the code that produced the scores in this repository, published as the record of what was run.

The protocol, the validation, the hardware needed and the per-model notes are in [`scoring/README.md`](scoring/README.md). Our raw results are in `data/scores/`: one row per checkpoint in `our_scores.csv`, and the loss of every file in `per_file/<run>.json`, so any score here can be recomputed, or aggregated differently, without a GPU.

## What is in the repository

```
figure/                      the figure (PNG, PDF, SVG), with and without post-trained models
data/loss_points.csv         every point of the three panels, with its source
data/line_robustness.csv     how stable the line is
data/scores/                 our own scores: one row per checkpoint, and the loss of every file
data/sources/                numbers taken from others (see data/README.md)
scripts/                     data assembly, plotting, checks
scoring/                     how the scores were measured, and how to measure them again
fonts/                       Inter, the typeface of the figure (SIL Open Font License)
```

## Sources and credit

- Anthropic, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) (4 Dec 2026): the first two panels and the design of the figure. The OpenAI panel reproduces OpenAI's [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/) (22 Nov 2026) as shown there.
- [UncheatableEval](https://github.com/Jellyfish042/uncheatable_eval): the text, dataset `Jellyfish042/UncheatableEval-2026-10`, and the evaluator whose arithmetic we follow.
- [Marin](https://github.com/marin-community/marin), [issue 12173](https://github.com/marin-community/marin/issues/12173): the list of 960 screened files, the protocol, and the scores of 16 checkpoints.
- Elie Bakouch, [Pre-training Index](https://eliebak.com/pretraining-index): per-document scores, used as a cross-check and for checkpoints that neither Marin nor we scored.
- [Epoch AI](https://epoch.ai/eci), Epoch Capabilities Index, accessed 4 Dec 2026, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): used to decide which models count as frontier models. `data/sources/epoch_eci_open_weight.csv` holds its open-weight rows, with columns renamed.
- Used in the notes above and to tell pretrain checkpoints from post-trained weights: the table [Perplexity of open-weight base models on fresh pretraining-like data](https://github.com/astOwOlfo/perplexity_and_benchmarks_public), Amazon's [Ergo page](https://www.aboutamazon.com/amazon-ergo), Microsoft AI's [Frontier pre-training report](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/), Thinking Machines' [Inkling 2 Small post](https://thinkingmachines.ai/news/inkling-2-small/) and the [UncheatableEval leaderboard data](https://huggingface.co/spaces/Jellyfish042/UncheatableEval).
- [Inter](https://rsms.me/inter/) by Rasmus Andersson and contributors.

## Licence

Code, our own scores and the third panel are under the MIT licence (`LICENSE`). The first two panels redraw Anthropic's figure and are not ours to license. Numbers taken from others, wherever they appear (`data/sources/`, `data/loss_points.csv`, the figure, this page), belong to the sources named above and are reproduced with attribution; Epoch AI's are under CC BY 4.0. The fonts in `fonts/` are under the SIL Open Font License (`fonts/OFL.txt`).

Scores, code and text were prepared with Claude Code, an AI coding assistant. The checks that were run on them are described in `scoring/README.md`.
