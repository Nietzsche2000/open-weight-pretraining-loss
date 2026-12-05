# Scoring a checkpoint

How the scores in `data/scores/` were measured, and how to measure them again.

## The measurement

- **Text.** The `content` column of the Hugging Face dataset `Jellyfish042/UncheatableEval-2026-10` at revision `87a300906c15c2433c5285035042dabdcbec0725`: the `github_cpp` and `github_python` rows, 500 each, minus 40 rows that the Marin project screened out ([marin-community/marin, issue 12173](https://github.com/marin-community/marin/issues/12173)). 470 C++ files and 490 Python files remain, 5.2 KB on average. The dataset keeps 60% of them whole and cuts the other 40%, keeping their beginning (7.4 KB at the median, 10 KB at most).
- **Tokens.** Each file is tokenised without special tokens, and one start token is put in front of it: the tokenizer's beginning-of-sequence token (BOS), or its end-of-sequence token (EOS) when it declares no BOS (Marin's rule). Every token of the file is predicted once. Two published rows start differently: GLM-4.5 Base with GLM's official two-token prefix `[gMASK]<sop>`, and Qwen 72B with a start token given by its id, because its tokenizer declares neither.
- **Chunks.** A file with more than 4,000 tokens is cut into chunks that each start again from the start token. This happens for one file with one tokenizer, except for the two models with a 2,048-token context, whose files are cut at 2,047 tokens.
- **Numerics.** Weights in bfloat16, one sequence per forward pass, cross-entropy on float32 logits, summed in float64.
- **Result.** Bits per byte of a language = summed negative log-likelihood in nats / (ln 2 × summed UTF-8 bytes of its files). The reported number is the plain mean of the C++ value and the Python value.

This follows the evaluator of [UncheatableEval](https://github.com/Jellyfish042/uncheatable_eval) and Marin's scorer for the same files; `modal_app/PROTOCOL_NOTES.md` lists what each of them does and where we differ.

## Check the tokenizer first

A repository can describe its tokenizer in up to three ways: the class that `transformers` builds (`hf`), `tokenizer.json` (`json`), and a sentencepiece model, `tokenizer.model` (`sentencepiece`). They do not always give the same token ids, and a model scored on ids it was not trained with looks much worse than it is.

We learned this from a wrong number. Our first Llama 2 70B run used the tokenizer that transformers 5.26.0 builds for a repository that ships only `tokenizer.model`. It splits indented lines differently from sentencepiece (`▁▁▁▁ if` instead of `▁▁▁ ▁if`), the ids matched sentencepiece's in 32 of 960 files, and the score came out at 0.471 bits per byte, worse than published scores of the smaller Llama 2 models. That run is not in this repository.

`score_checkpoint.py` therefore runs every description present in the repository over all files before it loads the model (but after downloading the checkpoint), and stops if they differ until `--tokenizer hf|json|sentencepiece` says which to use. Of the checkpoints here, six needed a choice: sentencepiece for Llama 2 70B, Yi 34B and Jamba v0.1; `tokenizer.json` for Qwen3 14B Base and Ripple 65B; and the transformers class for Qwen3.5 35B-A3B Base, where the two differ on one file. The column `tokenizer_used` of `data/scores/our_scores.csv` records the choice for every row.

## `score_checkpoint.py`: score one checkpoint on your own GPUs

```bash
pip install -r scoring/requirements.txt
python scoring/score_checkpoint.py --repo google/gemma-4-31B \
    --revision 5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89 --out gemma-4-31b.json
```

It downloads the dataset file, checks its SHA-256, builds the 960-file subset, downloads the checkpoint, and prints the C++, Python and mean values. The result file has the same per-file layout as `data/scores/per_file/`.

- **Hardware.** The weights are loaded in bfloat16, about 2 GB per billion parameters plus some headroom, spread over all visible GPUs. Four of the validation models (20B to 34B parameters) each fit on one 80 GB GPU, where they took 1 to 6 minutes to download and 2.5 to 5.5 minutes to score; Llama 2 70B ran on two 141 GB GPUs. Disk: the checkpoint and 231 MB of data. `--shard i/n` scores every n-th file so that several machines can share a run; `--merge` combines the parts.
- **Start token.** `--start auto` (default) is the rule above; `bos`, `eos` and `newline` force one. Some models are sensitive to it: see the `alt_*` columns of `data/scores/our_scores.csv`. There is no option for a start prefix or a start token id, so this script cannot reproduce the GLM-4.5 Base and Qwen 72B rows; the Modal code can.
- **Gated repositories.** Set `HF_TOKEN` in the environment or log in with the Hugging Face CLI.
- **Repository code.** `--trust-remote-code` runs Python from the model repository, which a few architectures need. It is off by default, and the script refuses to start with it while a Hugging Face token is available: use a machine or container with no credentials.
- `--limit N` scores the first N files of each language, as a smoke test. Such a result is not comparable with published numbers.

## `validate_on_modal.py`: the same on rented GPUs, with a comparison

```bash
pip install modal && modal setup
modal run scoring/validate_on_modal.py          # the models in scoring/validation/models.json
python scoring/compare_results.py               # prints the table again from the saved results
```

Each model gets its own GPU container on [Modal](https://modal.com), which runs `score_checkpoint.py` unchanged. The comparison is printed in aggregate and file by file.

The standalone scorer was run on five checkpoints and compared file by file with the runs behind the published scores (`scoring/validation/`). Between them they cover the BOS start, the EOS start, the 2,048-token chunking, the sentencepiece tokenizer choice and a model spread over two GPUs:

| Checkpoint | What it exercises | Standalone scorer: C++ / Python / mean | Against the published run | Other measurer |
|---|---|---|---|---|
| Gemma 4 31B | BOS start | 0.250829 / 0.380603 / 0.315716 | identical on all 960 files | Marin: 0.250811 / 0.380616 / 0.315713 |
| OLMo 3 32B | EOS start (no BOS declared) | 0.310345 / 0.446945 / 0.378645 | identical on all 960 files | |
| GPT-NeoX-20B | 2,048-token context, 395 files chunked | 0.414106 / 0.612082 / 0.513094 | identical on all 960 files | |
| Yi 34B | `--tokenizer sentencepiece` | 0.311924 / 0.468086 / 0.390005 | identical on all 960 files | |
| Llama 2 70B | `--tokenizer sentencepiece`, two GPUs | 0.298352 / 0.452609 / 0.375481 | identical on all 960 files | |
"Identical" means the same token count for every file and the same per-file loss to the four decimals that the published files keep.

What this does and does not show:

- The standalone scorer is a rewrite of the measurement in `modal_app/`, so the table shows that the rewrite is faithful, not that the measurement is right.
- The independent check of the measurement is Marin's published numbers for the checkpoints we both scored. Gemma 4 31B agrees to 0.00002 bits per byte. DeepSeek V3.2 Exp Base does not: our run reads 0.3054 against Marin's 0.3081 (C++ 0.1% lower, Python 1.3% lower), and we did not find the cause. Both are rows of `data/scores/our_scores.csv` with the `marin_*` columns filled.
- Not exercised by these five runs: repository code and gated repositories. Smaller checks on small models covered `--shard` with `--merge`, repositories with `.bin` weights only, and the three tokenizer choices; their result files are not included here.

## `modal_app/`: the code that produced `data/scores/`

The record of what was run, not a maintained tool. Before publishing, private settings were changed (the Modal environment name, local paths, output locations) and so was the User-Agent string of the model-information requests; nothing else. The cleaned copies were checked offline (they parse, import, and rebuild our tables from the saved results) but were not redeployed.

- `open_loss_app.py`: the Modal app `open-loss-scoring`. `prep_data` builds the 960-file subset; `_score_impl` is the measurement; the `score_*` functions run it on different GPUs. The rest downloads weights or checks tokenizers.
- `driver.py`: runs on your machine. It holds the model table (repository, release date, the evidence that each checkpoint is a pretrain checkpoint, a default GPU function), starts runs and collects results. Several published runs overrode the defaults (GPUs, number of shards, start tokens); `data/scores/our_scores.csv` records what each run used.
- `PROTOCOL_NOTES.md`: what the two reference implementations do, what this one does, the validation, and notes on each model (start tokens, tokenizers, weights stored in FP8, repository code, what failed). It is the working record written during the runs; where it differs from `data/scores/our_scores.csv`, the CSV is right.

### What it needs

- A Modal account with H100, H200 and B200 GPUs (up to eight per container) and the `modal` package.
- A Modal secret `huggingface-secret` holding `HF_TOKEN`, a Hugging Face read token. Only gated repositories use it (here Llama 3.1 405B), but the app refers to it, so create it first.
- Two Volumes, created on first deploy: `open-loss-scoring` (the subset with the text of the 960 files, and one result per shard) and `open-loss-weights` (weights of the largest models while they are scored).

### Order

```bash
modal secret create huggingface-secret HF_TOKEN=<your token>
modal deploy scoring/modal_app/open_loss_app.py
cd scoring/modal_app
python driver.py prep                     # expect sha256_matches_marin true, 470 + 490 files
python driver.py spawn gemma-4-31b        # one call per shard
python driver.py loop                     # polls until everything spawned is collected
python driver.py pipeline mixtral-8x22b   # large models: fetch into the weights Volume, then spawn
python driver.py rmweights mixtral-8x22b  # then delete the weights
```

Results land in `scoring/modal_app/results/` (`scores.csv` and `per_file/`); set `OPEN_LOSS_CSV` and `OPEN_LOSS_PERFILE` to write elsewhere. The Modal environment is your profile's active one, or `MODAL_ENVIRONMENT`. Working files (`state.json` with call ids, `rows.json`, `logs/`) appear next to the driver. `spawn` scores the repository's head commit at that moment; the commits we scored are in `data/scores/our_scores.csv`.

### Runs that did not use the table's defaults

The model table holds defaults, and some published runs overrode them. **Three of the overrides change the score**: without them the driver reproduces a number we rejected or did not report.

| Published run | Command | Why |
|---|---|---|
| `llama-2-70b__sp` | `python driver.py pipeline llama-2-70b '{"tag": "sp", "use_sentencepiece": true, "fn": "score_h200x3"}'` | the default tokenizer gives the invalid 0.471 |
| `yi-34b__sp` | `python driver.py pipeline yi-34b '{"tag": "sp", "use_sentencepiece": true}'` | the default tokenizer differs from sentencepiece |
| `glm-4.5-base__gmask` | `python driver.py pipeline glm-4.5-base '{"tag": "gmask", "starts": ["prefix:[gMASK]<sop>", "eos"], "n_shards": 2}'` | GLM's official start prefix |

The others change only GPUs, shards or the number of start tokens read: `deepseek-v3-base` and `deepseek-v3.1-base` (`{"fn": "score_b200x5", "n_shards": 3, "starts": ["bos"]}`), `ernie-4.5-300b-base` (`{"fn": "score_b200x5", "n_shards": 2}`), `trinity-large-base` and `trinity-large-truebase` (`{"fn": "score_b200x8", "starts": ["bos"]}`), `nemotron-3-ultra-base` (`{"n_shards": 2, "starts": ["bos", "newline"]}`), and `ripple-65b-base__tokjson` (`spawn_x ripple-65b-base '{"tag": "tokjson"}'`). Runs of the largest models went through `pipeline` instead of `spawn`.

### Token and repository code

The secret is attached only to the functions that fetch or score gated repositories. Repository code (`trust_remote_code`) runs only in the `score_rc_*` functions: no secret, both Volumes read-only, the result returned instead of written. `_score_impl` refuses repository code when a token variable is present. One limit: Modal's `restrict_modal_access` is not set, so code in a container can still reach the workspace through the container's Modal identity. For repositories you do not trust, use a workspace without secrets.

### Parts you can ignore

`_ranged_fetch`, `_download_repo`, `_resolve_cdn_url`, `dl_test`, `fetch_*`, `_copy_from_volume`, `weights_rm`, the weights Volume and the driver's `pipeline` and `rmweights` exist because long connections to the Hub's CDN were throttled. They only change how weights reach the GPU container; files are checked against the Hub's SHA-256.

### Known limits

- The app file is the last of many deployed versions. Data preparation and the scoring loop are the same in the first and the last; downloads, token guards, tokenizer options and recorded fields changed.
- Package versions in the image are not pinned. We used torch 2.15.0 and transformers 5.26.0.
- Some functions and table entries never produced a score, among them the vLLM route built for ERNIE 5.5 Flash Base, whose run was stopped. `PROTOCOL_NOTES.md` lists them.
- A few comments in the app predate later changes: the opening "nothing is executed from a model repo" predates `score_rc_*`.

## From the runs to `data/scores/`

`data/scores/our_scores.csv` is the driver's table with these changes: `run_tag` is renamed `run`; three columns comparing with other text sets are removed; the three scores are recomputed from the per-file sums to six decimals; the two validation runs are in the same table; runs that were superseded or found invalid are left out (the first Llama 2 70B and Ripple 65B runs, two earlier Yi 34B runs, and the GLM-4.5 Base run with an EOS start, whose value is kept in the `alt_*` columns); and the evidence text for DeepSeek V3.1 Base is replaced by the quotation from DeepSeek's model card, which the driver's table does not have. `data/scores/per_file/<run>.json` is the driver's per-file result with the same renaming.
