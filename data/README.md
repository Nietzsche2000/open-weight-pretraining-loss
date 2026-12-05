# Data

## Built by the scripts

| File | Built by | Content |
|---|---|---|
| `loss_points.csv` | `scripts/build_data.py` | One row per point of the three panels. |
| `line_robustness.csv` | `scripts/check_line.py` | For each open-weight pretrain checkpoint: is it on the line, on C++ alone, on Python alone, and in what share of 2,000 resamples of the files. |

Columns of `loss_points.csv`:

- `panel`: `Anthropic`, `OpenAI` or `Open-weight`.
- `series`: `frontier` (on the line), `other` (pretrain checkpoint off the line; for the Anthropic panel, other released models), `post` (post-trained weights), `internal` (the labs' unreleased models), `removed` (scored, left off the figure: see the README).
- `tier`: `frontier_model` for open-weight checkpoints of frontier models. The figure draws rows with `series` = `frontier` or `tier` = `frontier_model`.
- `label`, `date_iso`, `date_decimal`, `loss`, `unit`.
- `checkpoint_kind`: `base` (pretrain checkpoint), `base_doubt` (called a base by its developer, but the model card describes synthetic instruction data or a mid-training stage; never on the line), `post`.
- `cpp_bpb`, `python_bpb`: the two language scores whose mean is `loss` (open-weight rows).
- `hf_repo`, `source`, `source_url`.

## Our own scores: `scores/`

- `our_scores.csv`: one row per checkpoint we scored. Repository and revision, release date and where the date comes from (`date_basis`), why the checkpoint is taken to be a pretrain checkpoint (`kind_evidence`), the scores (`cpp_bpb`, `python_bpb`, `mean_bpb`), the start token, which tokenizer produced the ids (`tokenizer_used`), a second reading with another start token where one was taken (`alt_*`), the same sums in UncheatableEval's bfloat16 arithmetic (`*_ue_bf16`), hardware, library versions, and notes. Two rows have the `marin_*` columns filled: validation runs of checkpoints that Marin also scored (Gemma 4 31B, DeepSeek V3.2 Exp Base). They are not plotted; the figure uses Marin's numbers for those checkpoints.
- `per_file/<run>.json`: the loss of every one of the 960 files for that run. `per_file` is a list of `{row, cat, n_bytes, n_tok, nll}`: `row` is the zero-based row of the file in the UncheatableEval October table, `n_bytes` its UTF-8 length, `n_tok` its length in the model's tokens, and `nll` the summed negative log-likelihood in nats for each start token used (the first entry of `modes` is the reported one). Bits per byte of a language = sum of `nll` / (ln 2 × sum of `n_bytes`).

The files contain no text of the dataset, only row numbers and losses.

## Numbers taken from others: `sources/`

| File | Source | How it was obtained |
|---|---|---|
| `anthropic_figure1.csv` | Anthropic, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier), Figure 1 | The chart data embedded in the article's page, read on 4 Dec 2026. `x` is the date as a decimal year, `y` the loss as plotted. |
| `marin_issue_12173.csv` | Marin project, [issue 12173](https://github.com/marin-community/marin/issues/12173#issuecomment-7123635238) | The 16 checkpoints of the file `october-model-timeline.json` attached to the issue: scores on the 960 files, release dates and the commit each date is read from. |
| `pretraining_index_960.csv` | Elie Bakouch, [Pre-training Index](https://eliebak.com/pretraining-index) | Computed with `scripts/build_index_scores.py` from the per-document scores embedded in the page (data built 26 Nov 2026; our copy was saved on 4 Dec 2026, 17,446,221 bytes, SHA-256 `54346d4eb311e21c5d2f1a12291f5986554fa8174659c2122c3fa06368f33aa5`), restricted to the same 960 files. `checkpoint_kind` is the index's own label. The page itself is not redistributed. |
| `epoch_eci_open_weight.csv` | [Epoch AI](https://epoch.ai/eci), Epoch Capabilities Index (`https://epoch.ai/data/eci_scores.csv`), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The open-weight rows of the file as downloaded on 4 Dec 2026, values unchanged, columns renamed or dropped. A capability score of the released model, not a loss. |

The text itself is the Hugging Face dataset `Jellyfish042/UncheatableEval-2026-10` at revision `87a300906c15c2433c5285035042dabdcbec0725` (categories `github_cpp` and `github_python`). It is downloaded by the scorer and is not stored here. The 40 rows that Marin screened out are listed in `scoring/score_checkpoint.py`.
