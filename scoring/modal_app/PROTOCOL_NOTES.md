# Scoring open-weight base checkpoints on Marin's 960 October files

Written 2026-12-04. Code: `scoring/modal_app/open_loss_app.py` (Modal app `open-loss-scoring`) and
`scoring/modal_app/driver.py`. Results: `data/scores/our_scores.csv` (one row per checkpoint) and
`data/scores/per_file/<run>.json` (per-file NLL). Paths are from the repository root.

## What the two reference code bases do

**UncheatableEval** (`evaluator.py`, `eval_hf_model`, github.com/Jellyfish042/uncheatable_eval, master at 2026-11-17):
- Text is the dataset's `content` column (already truncated by the crawler), grouped by `category`.
- Each document is tokenised with `add_special_tokens=False` and cut into chunks of `chunk_size` = 4,000 tokens.
- One start token is put in front of every chunk. Which one is a per-model setting (`bos_mode`): BOS, EOS or the
  newline token, chosen with `bos_mode_finder.py` as whichever gives the lowest loss on a small dev set.
- Loss is the summed cross-entropy of every document token; logits are cast to bfloat16 for the cross-entropy and
  the per-document sum is taken in bfloat16. Models run in bfloat16, batch size 1.
- bits per byte = (mean NLL per document) / (mean UTF-8 bytes per document) / ln 2, which equals
  sum NLL / (ln 2 x sum bytes).

**Marin** (issue 12173 and its scorer `snowball_uncheatable_losses.py`, `levanter/main/perplexity_gap.py`):
- Same text, same byte denominator: `byte_weighted_bits_per_byte = loss_sum / (ln 2 x scored_bytes)`, with the
  whole document's UTF-8 bytes in the denominator.
- "4,096-token windows"; for its own models, windows overlap by one token so every next-token target is scored
  once. Precision for its own models: bf16 parameters and compute, float32 output.
- Start token for outside checkpoints: the tokenizer's native BOS; EOS when no BOS is declared; GLM's official
  `[gMASK]<sop>`.
- October table: categories `github_cpp` and `github_python` of `Jellyfish042/UncheatableEval-2026-10` at revision
  `87a300906c15c2433c5285035042dabdcbec0725`, minus 40 listed row indices, leaving 470 C++ and 490 Python files;
  per-language bits per byte, then the plain mean of the two languages.

## What this scorer implements

- File selection: the pinned parquet (SHA-256 `bf8a59a3...0748f`, equal to Marin's), 7,500 rows; C++ is rows
  4000-4499 and Python rows 6000-6499; the 40 excluded indices are 30 C++ and 10 Python; 470 + 490 remain
  (2,252,924 and 2,697,392 bytes). The subset is stored on the Modal Volume `open-loss-scoring` at
  `data/ue_2026_10_code960.json`.
- Scoring (transformers 5.26.0, torch 2.15.0): tokenise with `add_special_tokens=False`; one start token, then the
  document; every document token is scored once; chunks of 4,000 document tokens (needed for one document only:
  the longest document is at most 3,584 tokens under every tokenizer except Yi 34B's, where one document has
  4,256 tokens and is cut once), or the model's context minus one where the context is 2,048 tokens. Weights in bfloat16, batch size 1. Cross-entropy on float32 logits, accumulated in float64. The
  UncheatableEval bfloat16 variant is computed alongside as a check.
- Start token: Marin's rule (BOS, else EOS) is the reported value. For most models a second reading with the
  newline token (and EOS where both exist) is stored in the `alt_*` columns.
- bits per byte per language = sum NLL / (ln 2 x sum bytes); `mean_bpb` = mean of the two languages.

## Validation

`google/gemma-4-31B` at revision `5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89`, 960 files, BOS start:

| | C++ | Python | mean |
|---|---|---|---|
| this scorer (float32 cross-entropy) | 0.25083 | 0.38060 | 0.31572 |
| this scorer, UncheatableEval's bfloat16 arithmetic | 0.25084 | 0.38054 | 0.31569 |
| Marin, October table | 0.25081 | 0.38062 | 0.31571 |

Agreement is within 0.00002 bits per byte per language.

A second check on the largest kind of checkpoint, weights released in FP8: `deepseek-ai/DeepSeek-V3.2-Exp-Base`
(already in Marin's table, so the run is a validation row of `data/scores/our_scores.csv`, with its `marin_*`
columns filled, and is not plotted).

| | C++ | Python | mean |
|---|---|---|---|
| this scorer | 0.23506 | 0.37578 | 0.30542 |
| Marin, October table (4 decimals) | 0.2353 | 0.3808 | 0.3081 |

C++ agrees; Python is 1.3% lower here and the mean 0.9% lower. The cause was not found. Ruled out: the tokenizer
(ids equal the repo's tokenizer.json on all 960 files under transformers 5.26.0 and under 4.46.3, the version
DeepSeek's cards name); document length (this run sits 0.1 to 0.2% below DeepSeek V3.1 Base in every length bin
of both languages, as the two models do in the table at github.com/astOwOlfo/perplexity_and_benchmarks_public: 0.3325 against 0.3332). Marin publishes aggregates
only for this model, so a per-file comparison is not possible from here.

## Things that differ between models

- **Start token matters for some models.** Nemotron 3 Nano Base scores 0.3706 with its BOS and 0.3445 with a
  newline start (7% lower). UncheatableEval's own configuration uses the newline start for that model; Marin's
  rule gives BOS. The CSV reports the BOS value and keeps the newline value in `alt_mean_bpb`. Qwen3 14B Base
  behaves the same way: 0.3581 with the EOS start that Marin's rule gives, 0.3402 with a newline (5% lower;
  UncheatableEval's own board has 0.3369). For the other models the second reading is within 1.3% of the
  reported one in either direction (DeepSeek V4 Flash Base 0.2871 against 0.2909 with a newline, Nemotron 3 Ultra
  0.2754 against 0.2724). GLM-4.5 Base reads 0.2918 with Marin's GLM prefix `[gMASK]<sop>` (the reported value),
  0.2908 with EOS (measured twice, identical) and 0.2901 with a newline. Laguna M.1 base and Jamba v0.1 collapse
  without their BOS (5.07 and 0.514 bits per byte with a newline start): those `alt_*` values are not usable
  readings.
- **2,048-token context** (GPT-NeoX-20B, OPT 66B): documents are cut into 2,047-token chunks, each restarted from
  the start token, so about 40-58% of documents lose context at one cut. Their loss is slightly overstated
  relative to the 4,096-context models.
- **Mirrors.** Llama 2 70B, Llama 3 70B and Llama 3.1 70B were read from NousResearch mirrors of Meta's gated
  repositories; every safetensors shard has the same SHA-256 as Meta's gated repo (checked through
  the Hub API). In the Llama 2 70B re-run, 4 of the 15 shards were fetched from Meta's own repo because the
  mirror's download stalled; the checksums are the same.
- **Gated repos.** `meta-llama/Meta-Llama-3.1-405B` is fetched with the token in the Modal secret
  `huggingface-secret` by CPU containers (`fetch_repo_gated`) into the weights Volume and scored by a function
  that holds no token. The secret is attached only to `check_gated`, `dl_test`, `fetch_files_gated`,
  `fetch_repo_gated` and the `score_gated_*` functions; `score_gated_h200x8` was tried first for this model and
  stopped when its download was throttled, before it produced a result. `tiiuae/falcon-180B` is refused for the
  token that was used (403).
- **Repository code.** Ripple 65B Base Preview has no class in transformers 5.26.0 (the newest release) and is
  loaded with `trust_remote_code=True` in a function that holds no token and mounts both Volumes read-only.
  Qwen 72B (first generation, November 2023) needs its own model and tokenizer code, written for transformers
  4.32; it runs the same way in a second image with transformers 4.37.2 (`score_rc_old_h200x2`). Its tokenizer
  declares neither BOS nor EOS, so the start token is `<|endoftext|>` (id 151643), what Marin's rule gives for
  the later Qwen models. Every other scored model loads with a built-in transformers class (CSV column
  `model_class`). Step 3.5 Flash
  Base would also need repository code, and its own repo does not contain it (see the list of models not
  scored).
- **ERNIE 5.5 Flash Base** has neither a transformers class nor repository code. Its model card prescribes vLLM
  0.32.0 with Baidu's `vLLM-ERNIE` plugin (pinned at commit `ba322a56`). That route was built
  (`score_vllm_*`, scoring from the server's `prompt_logprobs`), but the run was stopped before it produced a
  score. The route is therefore untested, and there is no value for this model here.
- **Weights released in FP8.** DeepSeek V3 Base, V3.1 Base, V3.2 Exp Base and V4 Flash Base are published by
  DeepSeek with their large matrices in 8-bit floating point (`F8_E4M3`; V3.1 and V4 also carry `float8_e8m0fnu`
  scale tensors). transformers 5.26.0 loads them as stored (`DeepseekV3ForCausalLM`, `DeepseekV32ForCausalLM`,
  `DeepseekV4ForCausalLM`).
  This is the lab's own release format, not a third-party quantised copy; the CSV column `dtype` says so. Every
  other model is scored from bfloat16 weights.
- **Shards and start tokens of the largest models.** DeepSeek V3 Base, DeepSeek V3.1 Base and the two Trinity
  checkpoints were scored with the BOS start only (no second reading), split over two or three shards of the 960
  files, to keep the runs short.
- **Tokenizer class.** For every repository the ids from `AutoTokenizer` were compared with the ids from the
  repo's own `tokenizer.json` on 60 documents (function `check_tokenizers` in the app). They agree everywhere except:
  Ripple 65B Base Preview, whose declared `GPT2Tokenizer` class makes transformers 5.26.0 produce a different
  tokenisation (96,270 tokens against 80,692) and a meaningless score of 0.667; it is scored with `tokenizer.json`
  directly, and the first run is kept out of the CSV (`driver.py invalidate`). That check had no ground truth for
  repos without a `tokenizer.json` and missed Llama 2 70B; the tokenizer gate below replaces it.
  A second check ran the tokenizer of every scored run over all 960 files (a separate CPU-only script, not
  included here):
  for each of them, decoding the token ids gives back the text byte for byte (4,950,316 bytes) with no unknown
  token, so the bytes in the denominator are exactly the bytes the model was scored on.
- **Downloads.** Long-lived connections to the Hub's CDN were throttled to well under 1 MB/s part-way through
  (the downloader reported them as too slow), which left every large download with a tail that never
  finished. The scorer now fetches weight files as many short ranged requests (64 MB each, fresh connection,
  dropped and re-queued when slow) and checks every file's SHA-256 against the Hub's metadata. Weights live on the
  container's own disk and vanish with it. The largest repositories (Mixtral 8x22B, Llama 3.1 405B, DeepSeek V3
  Base, DeepSeek V3.1 Base, ERNIE 4.5 300B, Nemotron 3 Ultra, Trinity Large) and every run after 23:25 UTC are
  the exception:
  they are fetched by parallel CPU containers into the Modal Volume `open-loss-weights` (280 to 1,120 GB each; nine of
  ten fetches took 3 to 15 minutes, one took 38), copied from there onto the GPU container's disk, and the folder is deleted after scoring. Some
  GPU containers copy from the Volume ten times slower than others; restarting the shard cures it.
- **GPU memory while loading.** transformers 5.26.0 rebuilds the expert weights of some mixture-of-experts
  checkpoints on the GPU during loading, which needs spare memory on every GPU and fragments PyTorch's allocator.
  With weights allowed to fill 90% of each GPU, Nemotron 3 Ultra (1,121 GB on eight B200) and Trinity Large
  (797 GB on five B200, then on eight H200 at 72%) ran out of memory. Trinity Large loads on eight B200 with a
  60% cap per GPU (spec key `mem_frac`). Nemotron 3 Ultra has no such room: at 80% the device map spills to disk,
  at 85% and 90% it runs out of memory; it loads at 85% once the allocator is told not to fragment
  (`cuda_alloc_conf = "expandable_segments:True"`).
- **Stale Volume views.** A warm container that is reused for a new run sees the weights Volume as it was when
  the container started. Llama 2 70B was copied incompletely that way (59 of 138 GB; the load then failed, so no
  wrong score came of it). `_copy_from_volume` now reloads the Volume first.
- **Slow tails in the Volume fetch.** One worker in ten gets throttled near the end of its group. The cure used
  here: list what is still missing in the Volume and fetch those files again with fresh workers
  (for Llama 2 70B from Meta's own repo, whose shards have the same SHA-256 as the mirror's).

## Tokenizer gate (added after a wrong Llama 2 70B score was found)

A later check found that the first Llama 2 70B value (0.4706) was an artefact: the repo ships only
`tokenizer.model`, and the tokenizer transformers 5.26.0 builds from it splits indented lines differently from
sentencepiece. A lossless round trip does not catch this; the ids have to be compared with the ground truth.

A separate CPU-only script (not included here; no token, no repository code) does that for every repository on all
960 files. Ground
truth: sentencepiece on the repo's own `tokenizer.model` where one exists; else a reference GPT-2 byte-level BPE
written out from OpenAI's encoder and fed the repo's `vocab.json` and `merges.txt`, where there is no
`tokenizer.json`; else the repo's `tokenizer.json` read with the `tokenizers` library. Results for 36 repositories
(the table below; the gated Llama 3.1 405B repo is not read here, its tokenizer.json agreed
with AutoTokenizer in the run's own 8-file check).

| repository | files identical to the ground truth | what was done |
|---|---|---|
| Llama 2 70B (AutoTokenizer) | 32 of 960 (sentencepiece) | re-scored with sentencepiece; old run excluded |
| Yi 34B (AutoTokenizer) | 0 of 960 (sentencepiece; first token of every file) | re-scored with sentencepiece |
| Yi 34B (tokenizer.json) | 802 of 960 (sentencepiece) | excluded |
| Jamba v0.1 (AutoTokenizer = tokenizer.json) | 937 of 960 (sentencepiece) | scored with sentencepiece from the start |
| Qwen3.5 35B-A3B Base, Qwen3 14B Base (AutoTokenizer) | 959 of 960 (tokenizer.json) | one file contains the literal text `<think>`, which AutoTokenizer turns into special tokens (2 tokens of 1.4 million; effect below 0.00002 bits per byte). Qwen3 14B Base is scored with tokenizer.json; the Qwen3.5 row is left as it is |
| all others (30), including OPT 66B against the reference GPT-2 BPE, Mixtral 8x7B and 8x22B and ERNIE 4.5 against sentencepiece | 960 of 960 | nothing |

The scorer has an option `use_sentencepiece` (ids from `sentencepiece.SentencePieceProcessor(tokenizer.model)
.encode(text)`, no BOS or EOS added, then the usual start token); the CSV column `tokenizer_used` says which
encoder produced the ids of each row.

## Later code changes

`open_loss_app.py`
1. `_score_impl`: spec key `use_sentencepiece` encodes with `sentencepiece.SentencePieceProcessor` on the repo's
   `tokenizer.model` (no BOS or EOS added); the result records `tokenizer.encoder` and
   `tokenizer.sentencepiece_agrees_on_8_docs`.
2. `_score_impl`: start mode `prefix:<text>` (several start tokens, e.g. `prefix:[gMASK]<sop>`); the start tokens
   are never scored (`lg = logits[0, len(pre) - 1:-1]`, `tgt = inp[0, len(pre):]`).
3. `_score_impl`: spec key `model_kwargs` is passed to `from_pretrained` (Jamba: `use_mamba_kernels=False`;
   Qwen-72B: `bf16=True`).
4. `_score_impl`: spec key `cuda_alloc_conf` sets `PYTORCH_CUDA_ALLOC_CONF` before torch touches CUDA.
5. `_score_impl`: `torch_dtype=` instead of `dtype=` when transformers is older than 5; token names in the result
   are forced to strings (tiktoken tokenizers return bytes).
6. `_copy_from_volume`: `wvol.reload()` first. A warm container that is reused sees the weights Volume as it was
   when the container started, and copied an incomplete folder (Llama 2 70B: 59 of 138 GB).
7. New image `rc_old_image` (Python 3.11, torch 2.3.1, transformers 4.37.2, accelerate 0.30.1, tiktoken, einops,
   transformers_stream_generator 0.0.4) and function `score_rc_old_h200x2` for repository code written for
   transformers 4.3x (Qwen-72B). Same rules as the other `score_rc_*` functions: no token, both Volumes read-only.

`driver.py`
1. `dtype_label()`: the `dtype` column says when the release itself stores matrices in FP8 (DeepSeek).
2. `write_csv()`: runs tagged `@validation` go to a separate validation table, not to the scores table (the
   published `data/scores/our_scores.csv` holds both).
3. `_cmd_spawn`: registry keys `use_sentencepiece` and `model_kwargs` are copied into the spec.
4. CSV: new last column `tokenizer_used` (helper `tokenizer_used()`); `notes` also takes the spec key `row_note`.
5. Registry: `qwen-72b`, `deepseek-v2-base`, `deepseek-llm-67b-base`, `jamba-v0.1`, `qwen3-14b-base`,
   `deepseek-v3.2-exp-base` (validation only), notes for ERNIE 4.5 and Qwen3 14B Base; `MARIN` holds the reference
   values for DeepSeek V3.2 Exp Base.

Helper scripts for the tokenizer gate, a byte-exact round-trip check and a check with an older transformers are
not included here.

## Checkpoint status

Every scored repository was checked against its model card; the evidence is in the CSV column `kind_evidence`,
and `checkpoint_kind` reads "base (doubt, see evidence)" where the card leaves room for doubt (a mid-training
stage, synthetic instruction data in pre-training, or no statement at all).

## Status of every model
Generated 2026-12-05 00:07 UTC.

| run | model | status | mean bits per byte | note |
|---|---|---|---|---|
| gemma-4-31b | Gemma 4 31B | scored | 0.31572 | bos start; Pre-training Index / ours = 1.0443 |
| llama-2-70b | Llama 2 70B | excluded | 0.47058 | 0.47058 is a tokenizer artefact: the repo ships only tokenizer.model and transformers 5.26.0 builds a fast tokenizer that splits indented lines differently from sentencepiece (ids equal sentencepiece in 32 of 960 files); superseded by llama-2-70b@sp, encoded with sentencepiece from the repo's tokenizer.model |
| llama-3-70b | Llama 3 70B | scored | 0.33502 | bos start |
| qwen2.5-72b | Qwen2.5 72B | scored | 0.32446 | eos start; newline start gives 0.32534 |
| mixtral-8x7b | Mixtral 8x7B | scored | 0.36387 | bos start |
| gpt-neox-20b | GPT-NeoX-20B | scored | 0.51309 | bos start |
| qwen2-72b | Qwen2 72B | scored | 0.34195 | eos start; newline start gives 0.34299 |
| mixtral-8x22b | Mixtral 8x22B | scored | 0.34431 | bos start |
| llama-3.1-70b | Llama 3.1 70B | scored | 0.33298 | bos start |
| qwen1.5-110b | Qwen1.5 110B | scored | 0.35005 | eos start; newline start gives 0.35102 |
| yi-34b | Yi 34B | excluded | 0.39013 | AutoTokenizer ids differ from sentencepiece in the first token of every file (0 of 960 files identical); superseded by yi-34b@sp (0.39000 against 0.39013 here) |
| opt-66b | OPT 66B | scored | 0.79011 | bos start |
| llama-3.1-405b | Llama 3.1 405B | scored | 0.31658 | bos start |
| deepseek-v4-flash-base | DeepSeek V4 Flash Base | scored | 0.28706 | bos start; newline start gives 0.29087; Pre-training Index / ours = 1.0308 |
| nemotron-3-super-base | Nemotron 3 Super Base | scored | 0.29643 | bos start; newline start gives 0.29479; Pre-training Index / ours = 1.0545 |
| nemotron-3-nano-base | Nemotron 3 Nano Base | scored | 0.3706 | bos start; newline start gives 0.34454; Pre-training Index / ours = 1.0634 |
| laguna-m1-base | Laguna M.1 base | scored | 0.31275 | bos start; newline start gives 5.07079; Pre-training Index / ours = 1.0379 |
| olmo-3-32b | OLMo 3 32B | scored | 0.37865 | eos start; newline start gives 0.37832; Pre-training Index / ours = 1.0815 |
| marin-32b-base | Marin 32B base | scored | 0.38995 | bos start; newline start gives 0.39081; Pre-training Index / ours = 1.0637 |
| seed-oss-36b-base | Seed OSS 36B Base | scored | 0.32268 | bos start; eos start gives 0.32173 |
| seed-oss-36b-base-wosyn | Seed OSS 36B Base (no synthetic data) | scored | 0.32308 | bos start; eos start gives 0.32249 |
| qwen3.5-35b-a3b-base | Qwen3.5 35B-A3B Base | scored | 0.33193 | eos start; newline start gives 0.33041 |
| qwen2.5-32b | Qwen2.5 32B | scored | 0.33405 | eos start; newline start gives 0.33509 |
| glm-4.5-base | GLM-4.5 Base | excluded | 0.29083 | superseded by glm-4.5-base@gmask, which starts with Marin's GLM prefix [gMASK]<sop> (0.29177) and keeps the EOS start as the second reading (0.29083, identical to this run); the newline start read 0.29014 here |
| trinity-large-truebase | Trinity Large TrueBase | scored | 0.35747 | bos start |
| ripple-65b-base | Ripple 65B Base Preview | excluded | 0.66674 | 0.667 bits per byte: AutoTokenizer maps the repo's declared GPT2Tokenizer class to a different tokenisation (96,270 tokens against 80,692 on 60 files); superseded by ripple-65b-base@tokjson, which encodes with the repo's tokenizer.json (0.31119) |
| step-3.5-flash-base | Step 3.5 Flash Base | cancelled |  | the Base repo ships no code and no tokenizer; retry loop stopped |
| nemotron-3-ultra-base@b200 | Nemotron 3 Ultra Base | cancelled |  | download throttled; switching to a fetch-to-Volume step |
| ernie-5.5-flash-base | ERNIE 5.5 Flash Base | cancelled |  | run stopped before it produced a score |
| ripple-65b-base@tokjson | Ripple 65B Base Preview | scored | 0.31119 | bos start; newline start gives 0.31191; Pre-training Index / ours = 1.0473; repository code (trust_remote_code); ids from tokenizer.json |
| yi-34b@tokjson | Yi 34B | excluded | 0.39077 | tokenizer.json ids equal sentencepiece in only 802 of 960 files; superseded by yi-34b@sp (sentencepiece from the repo's tokenizer.model) |
| nemotron-3-ultra-base | Nemotron 3 Ultra Base | scored | 0.27541 | bos start; newline start gives 0.27238; Pre-training Index / ours = 1.0388 |
| trinity-large-base | Trinity Large Base | scored | 0.32846 | bos start |
| deepseek-v3-base | DeepSeek V3 Base | scored | 0.29932 | bos start |
| deepseek-v3.1-base | DeepSeek V3.1 Base | scored | 0.30589 | bos start |
| ernie-4.5-300b-base | ERNIE 4.5 300B-A47B Base | scored | 0.36163 | bos start; newline start gives 0.35935 |
| deepseek-v3.2-exp-base@validation | DeepSeek V3.2 Exp Base | scored | 0.30542 | bos start |
| deepseek-llm-67b-base | DeepSeek LLM 67B Base | scored | 0.36596 | bos start; newline start gives 0.36708 |
| qwen3-14b-base | Qwen3 14B Base | scored | 0.35807 | eos start; newline start gives 0.34018; ids from tokenizer.json |
| qwen-72b | Qwen 72B | scored | 0.36732 | id start; newline start gives 0.36801; repository code (trust_remote_code) |
| jamba-v0.1 | Jamba v0.1 | scored | 0.36679 | bos start; newline start gives 0.51394; ids from sentencepiece |
| yi-34b@sp | Yi 34B | scored | 0.39 | bos start; ids from sentencepiece |
| llama-2-70b@sp | Llama 2 70B | scored | 0.37548 | bos start; ids from sentencepiece |
| deepseek-v2-base | DeepSeek V2 | scored | 0.34564 | bos start; newline start gives 0.34704 |
| glm-4.5-base@gmask | GLM-4.5 Base | scored | 0.29177 | prefix start; eos start gives 0.29083 |

Not scored:

- `tiiuae/falcon-180B`: gated; the account that was used had not accepted its terms (403)
- `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16`: not a pure pretrain checkpoint (card: continued pre-training plus software-engineering mid-training); needs repository code
- `stepfun-ai/Step-3.5-Flash-Base`: the repo holds weights and config only: no tokenizer and none of the code its config points to (both exist only in StepFun's post-trained repo), and transformers 5.26.0 rejects its config (45 layers against 46 layer types). Scoring it would need third-party code from another repo and an older transformers; not pursued (the Pre-training Index puts it at 0.3206 on its code column, behind DeepSeek V4 Flash Base at 0.2959)
- `stepfun-ai/Step-3.5-Flash-Base-Midtrain`: mid-trained variant by name
- `mistralai/Mistral-Large-3-675B-Base-2512`: 1.35 TB in a vLLM-only weight format; no transformers config
- `XiaomiMiMo/MiMo-V2.5-Pro-Base`: loads only with the repository's own code (auto_map); 1.03 TB stored partly in FP8
- `Amazon-FMR/Ergo-mxfp8 / Ergo-bf16`: post-trained model; transformers supports only the bf16 build (2.22 TB, more than eight B200 hold) and the MXFP8 build loads only in vLLM's dedicated Ergo image, not in a released vLLM
- `baidu/ERNIE-5.5-Flash-Base-BF16`: no transformers class exists, the vLLM 0.32.0 + Baidu plugin run was cancelled before it produced a score
- `moonshotai/Kimi-K2-Base, deepseek-ai/DeepSeek-V4-Pro-Base`: already in Marin's October table and not re-scored: Kimi K2 Base (1.03 TB) needs repository code, DeepSeek V4 Pro Base (1.6 TB) is more than eight B200 hold
- `deepseek-ai/DeepSeek-V3.2-Exp-Base`: already in Marin's October table; scored here only as a second validation (a row of data/scores/our_scores.csv that is not plotted)
