"""Local driver for the open-loss-scoring Modal app (environment: your Modal profile's, or MODAL_ENVIRONMENT).

  python3 driver.py prep                 # build the 960-file subset on the Volume, print stats
  python3 driver.py spawn KEY [KEY ...]  # start the shards of one or more models (records call ids)
  python3 driver.py respawn TAG SHARD .. # cancel and restart some shards
  python3 driver.py poll                 # one pass: collect finished calls, rewrite the CSV
  python3 driver.py loop [MINUTES]       # poll until everything spawned is collected
  python3 driver.py rebuild              # rebuild rows.json and the CSV from everything already collected
  python3 driver.py status
Results: results/scores.csv (one row per model, rewritten from rows.json) and results/per_file/<tag>.json, next to
this file; set OPEN_LOSS_CSV and OPEN_LOSS_PERFILE to write somewhere else. The repository's data/scores/ holds the
same results in a slightly tidied layout (see scoring/README.md).
"""

import csv
import json
import math
import os
import sys
import time
import urllib.request

import modal

ENV = os.environ.get("MODAL_ENVIRONMENT") or None  # None: the active environment of your Modal profile
APP = "open-loss-scoring"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "results")  # the driver's own output folder; not the repository's data/scores
STATE = os.path.join(HERE, "state.json")
ROWS = os.path.join(HERE, "rows.json")
CSV_PATH = os.environ.get("OPEN_LOSS_CSV") or os.path.join(DATA, "scores.csv")
PERFILE = os.environ.get("OPEN_LOSS_PERFILE") or os.path.join(DATA, "per_file")
UA = "model-info-client/1.0 (python-urllib)"
# Optional comparison tables, skipped when unset or absent (the pti_* and aether_* columns then stay empty):
# OPEN_LOSS_PTI_CSV needs columns hf_repo, group_unch_github_code_bpb;
# OPEN_LOSS_AETHER_CSV needs columns base_checkpoint_hf_path, text_set, bits_per_byte.
PTI_CSV = os.environ.get("OPEN_LOSS_PTI_CSV", "")
AETHER_CSV = os.environ.get("OPEN_LOSS_AETHER_CSV", "")

# Marin's October numbers on the same 960 files (issue 12173, october-model-timeline.json)
MARIN = {"google/gemma-4-31B": {"cpp": 0.2508108730867203, "python": 0.3806157947075018},
         "deepseek-ai/DeepSeek-V3.2-Exp-Base": {"cpp": 0.2353, "python": 0.3808}}  # issue 12173 table, 4 decimals

DEFAULT_ALLOW = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "tokenizer*"]
NO_BOS = "tokenizer declares no BOS: EOS start (Marin's rule); newline start kept as a second reading"
MIRROR = "ungated mirror; every safetensors shard has the same SHA-256 as {}"
PY = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.py"]
RC_NOTE = "loaded with the repository's own code (trust_remote_code); transformers 5.26.0 has no built-in class"

# release_date = public release of the weights; date_basis says where the date comes from.
# kind_evidence = why this is taken to be the pretrained (base) checkpoint.
MODELS = {
    # ---- validation
    "gemma-4-31b": dict(model="Gemma 4 31B", repo="google/gemma-4-31B", fn="score_h100x1", n_shards=4,
                        starts=["bos"], attn="sdpa", release_date="2026-04-02",
                        date_basis="Marin: Hugging Face release commit",
                        kind_evidence="google/gemma-4-31B-it lists this repo as its base_model; Microsoft and Marin treat it as the base checkpoint (Bakouch's index labels it post-trained)",
                        notes="validation run against Marin"),
    # ---- history batch
    "llama-2-70b": dict(model="Llama 2 70B", repo="NousResearch/Llama-2-70b-hf", fn="score_h200x2", n_shards=2,
                        starts=["bos"], release_date="2023-07-18", date_basis="Meta release announcement",
                        kind_evidence="Meta's pretrained model (the chat model is a separate repo)",
                        notes=MIRROR.format("meta-llama/Llama-2-70b-hf")),
    "llama-3-70b": dict(model="Llama 3 70B", repo="NousResearch/Meta-Llama-3-70B", fn="score_h200x2", n_shards=2,
                        starts=["bos"], release_date="2024-04-18", date_basis="Meta release announcement",
                        kind_evidence="Meta's pretrained model (Instruct is a separate repo)",
                        notes=MIRROR.format("meta-llama/Meta-Llama-3-70B")),
    "qwen2.5-72b": dict(model="Qwen2.5 72B", repo="Qwen/Qwen2.5-72B", fn="score_h200x2", n_shards=2,
                        starts=["eos", "newline"], release_date="2024-09-19",
                        date_basis="Alibaba release announcement",
                        kind_evidence="model card: base language model, Training Stage: Pretraining", notes=NO_BOS),
    "mixtral-8x7b": dict(model="Mixtral 8x7B", repo="mistralai/Mixtral-8x7B-v0.1", fn="score_h200x1", n_shards=2,
                         starts=["bos"], release_date="2023-12-11", date_basis="Mistral release announcement",
                         kind_evidence="model card: pretrained generative model (Instruct is a separate repo)"),
    "gpt-neox-20b": dict(model="GPT-NeoX-20B", repo="EleutherAI/gpt-neox-20b", fn="score_h100x1", n_shards=2,
                         starts=["bos"], release_date="2022-02-09",
                         date_basis="EleutherAI release (weights public 9 Feb 2022; Hugging Face repo created 2022-04-07)",
                         kind_evidence="pretrained only; no instruction-tuned variant exists",
                         notes="2,048-token context: documents are split into 2,047-token chunks"),
    "qwen2-72b": dict(model="Qwen2 72B", repo="Qwen/Qwen2-72B", fn="score_h200x2", n_shards=2,
                      starts=["eos", "newline"], release_date="2024-06-06",
                      date_basis="Alibaba release announcement",
                      kind_evidence="model card: base language model (Instruct is a separate repo)", notes=NO_BOS),
    "mixtral-8x22b": dict(model="Mixtral 8x22B", repo="mistralai/Mixtral-8x22B-v0.1", fn="score_h200x3", n_shards=2,
                          starts=["bos"], release_date="2024-04-17",
                          date_basis="Mistral release announcement (weights first shared 10 Apr 2024)",
                          kind_evidence="model card: pretrained generative model (Instruct is a separate repo)"),
    "llama-3.1-70b": dict(model="Llama 3.1 70B", repo="NousResearch/Meta-Llama-3.1-70B", fn="score_h200x2",
                          n_shards=2, starts=["bos"], release_date="2024-07-23",
                          date_basis="Meta release announcement",
                          kind_evidence="Meta's pretrained model (Instruct is a separate repo)",
                          notes=MIRROR.format("meta-llama/Meta-Llama-3.1-70B")),
    "qwen1.5-110b": dict(model="Qwen1.5 110B", repo="Qwen/Qwen1.5-110B", fn="score_h200x2", n_shards=2,
                         starts=["eos", "newline"], release_date="2024-04-25",
                         date_basis="Alibaba release announcement", mem_frac=0.93,
                         kind_evidence="base language model (the chat model is a separate repo)", notes=NO_BOS),
    "opt-66b": dict(model="OPT 66B", repo="facebook/opt-66b", fn="score_h200x2", n_shards=2, starts=["bos"],
                    release_date="2022-06-23", date_basis="Hugging Face repo creation (paper 3 May 2022)",
                    allow_patterns=["*.bin", "*.json", "*.txt", "tokenizer*"],
                    kind_evidence="pretrained only", notes="2,048-token context; weights only as .bin"),
    "yi-34b": dict(model="Yi 34B", repo="01-ai/Yi-34B", fn="score_h100x1", n_shards=2, starts=["bos"],
                   release_date="2023-11-02", date_basis="01.AI release announcement",
                   kind_evidence="base model (the chat model is a separate repo)"),
    # ---- gated (token attached, never with remote code)
    "llama-3.1-405b": dict(model="Llama 3.1 405B", repo="meta-llama/Meta-Llama-3.1-405B", fn="score_h200x8",
                           gated=True, n_shards=2, starts=["bos"], release_date="2024-07-23",
                           date_basis="Meta release announcement",
                           kind_evidence="Meta's pretrained model (Instruct is a separate repo)",
                           notes="gated repo, fetched with the Hugging Face token by CPU containers; bf16 on eight H200"),
    # ---- recent base checkpoints
    "deepseek-v4-flash-base": dict(model="DeepSeek V4 Flash Base", repo="deepseek-ai/DeepSeek-V4-Flash-Base",
                                   fn="score_h200x6", n_shards=1, starts=["bos", "newline"],
                                   release_date="2026-04-24", date_basis="Marin: DeepSeek-V4 release commit",
                                   kind_evidence="repo name and DeepSeek-V4 report: released base checkpoint; the repo has no model card",
                                   notes="weights are stored partly in FP8 (F8_E4M3)"),
    "nemotron-3-super-base": dict(model="Nemotron 3 Super Base", fn="score_h200x3", n_shards=2,
                                  repo="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16",
                                  starts=["bos", "newline"], release_date="2026-03-10",
                                  date_basis="Hugging Face repo creation",
                                  kind_evidence="model card: base LLM trained from scratch with next-token prediction loss"),
    "nemotron-3-nano-base": dict(model="Nemotron 3 Nano Base", fn="score_h100x1", n_shards=1,
                                 repo="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
                                 starts=["bos", "newline"], release_date="2025-12-03",
                                 date_basis="Hugging Face repo creation",
                                 kind_evidence="model card: base LLM trained from scratch with next-token prediction loss"),
    "nemotron-3-ultra-base": dict(model="Nemotron 3 Ultra Base", fn="score_b200x8", n_shards=1,
                                  repo="nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-Base-BF16",
                                  starts=["bos"], release_date="2026-06-03", date_basis="Hugging Face repo creation",
                                  kind_evidence="model card: pre-trained base model (pre-training stage only)"),
    "laguna-m1-base": dict(model="Laguna M.1 base", repo="poolside/Laguna-M.1-base", fn="score_h200x4", n_shards=2,
                           starts=["bos", "newline"], release_date="2026-06-05",
                           date_basis="Hugging Face repo creation",
                           kind_evidence="model card: pre-trained base checkpoint, pre-training only, prior to post-training and RL"),
    "olmo-3-32b": dict(model="OLMo 3 32B", repo="allenai/Olmo-3-1125-32B", fn="score_h100x1", n_shards=2,
                       starts=["eos", "newline"], release_date="2025-11-04", date_basis="Hugging Face repo creation",
                       kind_evidence="Ai2's Base model (Instruct and Think are separate repos); DOUBT: the Base is the end of a staged recipe that includes a mid-training stage",
                       notes=NO_BOS),
    "marin-32b-base": dict(model="Marin 32B base", repo="marin-community/marin-32b-base", fn="score_h100x1",
                           n_shards=2, starts=["bos", "newline"], release_date="2025-10-25",
                           date_basis="Hugging Face repo creation", kind_evidence="model card: Marin 32B base model",
                           notes="weights stored in float32, run in bf16; 4,096-token context"),
    "seed-oss-36b-base": dict(model="Seed OSS 36B Base", repo="ByteDance-Seed/Seed-OSS-36B-Base", fn="score_h200x1",
                              n_shards=2, starts=["bos", "eos", "newline"], release_date="2025-08-20",
                              date_basis="ByteDance release note in the model card",
                              kind_evidence="model card: pre-trained model; DOUBT: this version's pre-training data includes synthetic instruction data (the woSyn repo is the one without)"),
    "seed-oss-36b-base-wosyn": dict(model="Seed OSS 36B Base (no synthetic data)", fn="score_h200x1", n_shards=2,
                                    repo="ByteDance-Seed/Seed-OSS-36B-Base-woSyn", starts=["bos", "eos", "newline"],
                                    release_date="2025-08-20", date_basis="ByteDance release note in the model card",
                                    kind_evidence="model card: pre-trained without synthetic instruction data"),
    "qwen3.5-35b-a3b-base": dict(model="Qwen3.5 35B-A3B Base", repo="Qwen/Qwen3.5-35B-A3B-Base", fn="score_h200x1",
                                 n_shards=2, starts=["eos", "newline"], release_date="2026-02-24",
                                 date_basis="Hugging Face repo creation",
                                 kind_evidence="model card: pre-trained only model, Training Stage: Pre-training",
                                 notes=NO_BOS),
    "qwen2.5-32b": dict(model="Qwen2.5 32B", repo="Qwen/Qwen2.5-32B", fn="score_h100x1", n_shards=2,
                        starts=["eos", "newline"], release_date="2024-09-19",
                        date_basis="Alibaba release announcement",
                        kind_evidence="model card: base language model, Training Stage: Pretraining", notes=NO_BOS),
    "trinity-large-truebase": dict(model="Trinity Large TrueBase", repo="arcee-ai/Trinity-Large-TrueBase",
                                   fn="score_h200x8", n_shards=1, starts=["bos", "newline"],
                                   release_date="2026-01-27", date_basis="Hugging Face repo creation",
                                   kind_evidence="model card: 10T-token pre-anneal pretraining checkpoint with no instruction data"),
    "trinity-large-base": dict(model="Trinity Large Base", repo="arcee-ai/Trinity-Large-Base", fn="score_h200x8",
                               n_shards=1, starts=["bos", "newline"], release_date="2026-01-27",
                               date_basis="Hugging Face repo creation",
                               kind_evidence="model card: full 17T-token pretrained foundation model, no instruction data; DOUBT: includes mid-training anneals"),
    "glm-4.5-base": dict(model="GLM-4.5 Base", repo="zai-org/GLM-4.5-Base", fn="score_h200x8", n_shards=1,
                         starts=["auto", "newline"], release_date="2025-07-28",
                         date_basis="Z.ai release announcement (Hugging Face repo created 2025-07-20)",
                         kind_evidence="model card: 'This is a base model, not for chat'"),
    "deepseek-v3-base": dict(model="DeepSeek V3 Base", repo="deepseek-ai/DeepSeek-V3-Base", fn="score_h200x8",
                             n_shards=1, starts=["bos", "newline"], release_date="2024-12-26",
                             date_basis="DeepSeek release announcement",
                             kind_evidence="model card: the base model after pre-training (the chat model is a separate repo)",
                             notes="weights are stored partly in FP8 (F8_E4M3)"),
    "deepseek-v3.1-base": dict(model="DeepSeek V3.1 Base", repo="deepseek-ai/DeepSeek-V3.1-Base", fn="score_h200x8",
                               n_shards=1, starts=["bos", "newline"], release_date="2025-08-19",
                               date_basis="Hugging Face repo creation",
                               kind_evidence="repo name; DOUBT: the model card gives no statement on the training stage",
                               notes="weights are stored partly in FP8 (F8_E4M3)"),
    # ---- added later on 4 Dec
    "qwen-72b": dict(model="Qwen 72B", repo="Qwen/Qwen-72B", fn="score_rc_old_h200x2", n_shards=2,
                     starts=["id:151643", "newline"], release_date="2023-11-30",
                     date_basis="Alibaba Cloud release announcement (Hugging Face repo created 2023-11-26)",
                     allow_patterns=PY + ["*.tiktoken"], model_kwargs={"bf16": True},
                     kind_evidence="model card: Qwen-72B is the pretrained language model (Qwen-72B-Chat is a separate repo)",
                     notes="loaded with the repository's own model and tokenizer code (trust_remote_code) under "
                           "transformers 4.37.2, the generation that code was written for; the tokenizer declares "
                           "neither BOS nor EOS: start token <|endoftext|> (id 151643), newline as a second reading"),
    "deepseek-v2-base": dict(model="DeepSeek V2", repo="deepseek-ai/DeepSeek-V2", fn="score_h200x8", n_shards=2,
                             starts=["bos", "newline"], release_date="2024-05-06", mem_frac=0.55,
                             date_basis="DeepSeek release announcement (Hugging Face repo created 2024-04-22)",
                             kind_evidence="model card: download table lists DeepSeek-V2 apart from DeepSeek-V2-Chat (RL); "
                                           "its results are reported under 'Base Model'"),
    "deepseek-llm-67b-base": dict(model="DeepSeek LLM 67B Base", repo="deepseek-ai/deepseek-llm-67b-base",
                                  fn="score_h200x2", n_shards=2, starts=["bos", "newline"], release_date="2023-11-29",
                                  date_basis="DeepSeek release announcement (Hugging Face repo creation)",
                                  allow_patterns=["*.bin", "*.json", "*.txt", "tokenizer*"],
                                  kind_evidence="model card: 67B Base, trained from scratch on 2 trillion tokens (the Chat model is a separate repo)",
                                  notes="weights only as .bin"),
    "jamba-v0.1": dict(model="Jamba v0.1", repo="ai21labs/Jamba-v0.1", fn="score_h200x2", n_shards=2,
                       starts=["bos", "newline"], release_date="2024-03-28", mem_frac=0.60,
                       date_basis="AI21 release announcement (Hugging Face repo creation)",
                       use_sentencepiece=True, model_kwargs={"use_mamba_kernels": False},
                       kind_evidence="model card: 'the base version of Jamba', a pretrained mixture-of-experts generative text model",
                       notes="run without the optimised Mamba kernels (use_mamba_kernels=False)"),
    "qwen3-14b-base": dict(model="Qwen3 14B Base", repo="Qwen/Qwen3-14B-Base", fn="score_h100x1", n_shards=2,
                           starts=["eos", "newline"], release_date="2025-04-28", use_tokenizer_json=True,
                           date_basis="Alibaba release announcement (Hugging Face repo creation)",
                           kind_evidence="model card: Training Stage: Pretraining",
                           notes=NO_BOS + "; start-token sensitive: the newline start reads 5% lower, and "
                                          "UncheatableEval's own board has 0.3369 for this model"),
    # second validation model: already in Marin's October table; scored only to check the FP8 path against it
    "deepseek-v3.2-exp-base": dict(model="DeepSeek V3.2 Exp Base", repo="deepseek-ai/DeepSeek-V3.2-Exp-Base",
                                   fn="score_b200x5", n_shards=3, starts=["bos"], release_date="2025-09-29",
                                   date_basis="DeepSeek release announcement",
                                   kind_evidence="repo name; DOUBT: the model card is empty (Marin lists it as a base checkpoint)",
                                   notes="validation run against Marin's October table (C++ 0.2353, Python 0.3808, mean "
                                         "0.3081); weights are stored partly in FP8 (F8_E4M3)"),
    "ernie-4.5-300b-base": dict(model="ERNIE 4.5 300B-A47B Base", repo="baidu/ERNIE-4.5-300B-A47B-Base-PT",
                                fn="score_h200x8", n_shards=1, starts=["auto", "newline"], release_date="2025-06-30",
                                date_basis="Baidu release announcement (30 Jun 2025)",
                                kind_evidence="model card: text MoE Base model, Training Stage: Pretraining; text completion only",
                                notes="no outside reference value exists for this checkpoint; tokenizer checked "
                                      "(ids equal the repo's tokenizer.json, text round-trips exactly)"),
    "mimo-v2.5-pro-base": dict(model="MiMo V2.5 Pro Base", repo="XiaomiMiMo/MiMo-V2.5-Pro-Base", fn="score_h200x8",
                               n_shards=1, starts=["auto", "newline"], release_date="2026-04-01",
                               date_basis="Hugging Face repo creation (to be confirmed)",
                               kind_evidence="repo name: Base; model card to be confirmed"),
    # ---- served with vLLM + the developer's plugin (third-party code; no token, results Volume read-only)
    "ernie-5.5-flash-base": dict(model="ERNIE 5.5 Flash Base", repo="baidu/ERNIE-5.5-Flash-Base-BF16",
                                 fn="score_vllm_b200x8", n_shards=1, starts=["bos", "newline"], all_files=True,
                                 params_B=286.2,
                                 release_date="2026-10-21", date_basis="Hugging Face repo creation",
                                 kind_evidence="model card: the checkpoint at the end of pre-training, before any mid- or post-training",
                                 notes="bf16 weights; no transformers class exists, so served with vLLM 0.32.0 plus Baidu's vLLM-ERNIE plugin (third-party code) and scored from the server's prompt log-probabilities"),
    "ernie-5.5-flash-base-fp8": dict(model="ERNIE 5.5 Flash Base (FP8 weights)", repo="baidu/ERNIE-5.5-Flash-Base",
                                     fn="score_vllm_h200x8", n_shards=1, starts=["bos", "newline"], all_files=True,
                                     params_B=286.2,
                                     release_date="2026-10-21", date_basis="Hugging Face repo creation",
                                     kind_evidence="model card: the checkpoint at the end of pre-training, before any mid- or post-training",
                                     notes="FP8 WEIGHTS (Baidu's default release), not bf16; served with vLLM 0.32.0 plus Baidu's vLLM-ERNIE plugin (third-party code) and scored from the server's prompt log-probabilities"),
    # ---- load only with repository code (no token in these containers, results Volume read-only)
    "ripple-65b-base": dict(model="Ripple 65B Base Preview", repo="ricursiveAI/Ripple-65B-Base-Preview",
                            fn="score_rc_h200x2", n_shards=2, starts=["bos", "newline"], release_date="2026-10-14",
                            date_basis="Hugging Face repo creation",
                            kind_evidence="model card: pretrain-only checkpoint without any midtraining or synthetic QA data",
                            notes=RC_NOTE + "; text encoded with the repo's tokenizer.json, because transformers 5.26.0 maps its declared GPT2Tokenizer class to a different tokenisation",
                            allow_patterns=PY, use_tokenizer_json=True),
    "step-3.5-flash-base": dict(model="Step 3.5 Flash Base", repo="stepfun-ai/Step-3.5-Flash-Base",
                                fn="score_rc_h200x4", n_shards=1, starts=["auto", "newline"],
                                release_date="2026-03-02", date_basis="Hugging Face repo creation",
                                kind_evidence="repo name; StepFun publishes a separate Base-Midtrain repo, so this is taken as the pre-midtrain checkpoint",
                                notes=RC_NOTE, allow_patterns=PY),
}


def hf_model_info(repo):
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def save_json(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def fn(name):
    return modal.Function.from_name(APP, name, environment_name=ENV)


class state_lock:
    """One writer at a time for state.json / rows.json (the poller and manual commands share them)."""

    def __enter__(self):
        import fcntl

        self.f = open(os.path.join(HERE, "state.lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def cmd_prep():
    toks = ["google/gemma-4-31B", "EleutherAI/gpt-neox-20b", "Qwen/Qwen2.5-72B", "mistralai/Mixtral-8x7B-v0.1",
            "NousResearch/Llama-2-70b-hf", "NousResearch/Meta-Llama-3-70B"]
    out = fn("prep_data").remote(toks)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    save_json(os.path.join(HERE, "logs", "prep.json"), out)
    print(json.dumps(out, indent=1))


def _cmd_spawn(keys, extra=None):
    st = load_json(STATE, {})
    for key in keys:
        m = MODELS[key]
        tag = key if not (extra and extra.get("tag")) else f"{key}@{extra['tag']}"
        if tag in st and not (extra or {}).get("force"):
            print(f"{tag}: already spawned, skipping")
            continue
        info = hf_model_info(m["repo"])  # the public API returns the commit sha for gated repos too
        spec = {"name": tag.replace("@", "__"), "repo": m["repo"], "revision": info["sha"], "starts": m["starts"],
                "n_shards": m["n_shards"]}
        for k in ("attn", "allow_patterns", "mem_frac", "chunk", "serve_args", "dtype_label", "params_B", "dp",
                  "min_dl_mb_s", "workers", "was_gated", "gpu_util", "max_model_len", "use_tokenizer_json",
                  "use_sentencepiece", "model_kwargs"):
            if k in m:
                spec[k] = m[k]
        fn_name = m["fn"]
        for k, v in (extra or {}).items():
            if k == "fn":
                fn_name = v
            elif k not in ("tag", "force"):
                spec[k] = v
        f = fn(fn_name)
        calls = []
        for s in range(spec["n_shards"]):
            fc = f.spawn({**spec, "shard": s})
            calls.append({"shard": s, "call_id": fc.object_id, "status": "running"})
        st[tag] = {"key": key, "spec": spec, "fn": fn_name, "calls": calls, "hf_created_at": info.get("createdAt"),
                   "spawned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "collected": False}
        save_json(STATE, st)
        print(f"{tag}: spawned {len(calls)} shard(s) on {fn_name} at revision {info['sha'][:12]}")


def cmd_spawn(keys, extra=None):
    with state_lock():
        return _cmd_spawn(keys, extra)


FIELDS = ["model", "hf_repo", "revision", "release_date", "date_basis", "hf_created_at", "checkpoint_kind",
          "kind_evidence", "params_B", "cpp_bpb", "python_bpb", "mean_bpb", "n_cpp_files", "n_python_files",
          "window_tokens", "dtype", "start_token", "gpus", "docs_chunked", "total_tokens", "cpp_bpb_ue_bf16",
          "python_bpb_ue_bf16", "alt_start", "alt_cpp_bpb", "alt_python_bpb", "alt_mean_bpb", "alt2_start",
          "alt2_mean_bpb", "marin_cpp_bpb", "marin_python_bpb", "pti_code_bpb", "pti_over_ours", "aether_code_bpb",
          "remote_code", "gated_repo", "model_class", "torch", "transformers", "run_tag", "notes", "tokenizer_used"]

OFFICIAL = {"NousResearch/Llama-2-70b-hf": "meta-llama/Llama-2-70b-hf",
            "NousResearch/Meta-Llama-3-70B": "meta-llama/Meta-Llama-3-70B",
            "NousResearch/Meta-Llama-3.1-70B": "meta-llama/Meta-Llama-3.1-70B",
            "baidu/ERNIE-5.5-Flash-Base-BF16": "baidu/ERNIE-5.5-Flash-Base"}


def _sanity_refs():
    pti, aeth = {}, {}
    if os.path.exists(PTI_CSV):
        for r in csv.DictReader(open(PTI_CSV)):
            try:
                pti[r["hf_repo"]] = float(r["group_unch_github_code_bpb"])
            except (KeyError, ValueError):
                pass
    if os.path.exists(AETHER_CSV):
        for r in csv.DictReader(open(AETHER_CSV)):
            if r.get("text_set") == "code":
                try:
                    aeth[r["base_checkpoint_hf_path"]] = float(r["bits_per_byte"])
                except (KeyError, ValueError):
                    pass
    return pti, aeth


def read_volume_result(name, shard, n_shards):
    """Read one shard's result JSON from the Volume (small files only)."""
    vol = modal.Volume.from_name(APP, environment_name=ENV)
    path = f"results/{name}__shard{shard}of{n_shards}.json"
    try:
        entries = [e for e in vol.listdir("results") if e.path == path]
        if not entries or entries[0].size > 5_000_000:
            return None
        return json.loads(b"".join(vol.read_file(path)))
    except Exception as e:
        print("volume read failed:", repr(e)[:200])
        return None


def dtype_label(r0):
    """bf16 unless the release itself stores matrices in FP8 (DeepSeek): say so in the dtype column."""
    f8 = sorted(x.replace("torch.", "") for x in (r0.get("param_dtypes") or []) if "float8" in x)
    if f8:
        return (f"weights as released by the lab: large matrices in FP8 ({', '.join(f8)}), other tensors bfloat16; "
                "cross-entropy in float32")
    return r0["dtype"]


def tokenizer_used(r0):
    """Which encoder produced the ids fed to the model (older results did not record it explicitly)."""
    t = r0.get("tokenizer", {})
    return t.get("encoder") or ("tokenizer.json (tokenizers library)" if t.get("tokenizer_json_used")
                                else f"AutoTokenizer ({t.get('class', '')})")


def build_row(tag, entry, results):
    m = MODELS[entry["key"]]
    rows = [r for res in results for r in res["per_file"]]
    assert len({r["row"] for r in rows}) == len(rows), "duplicate rows across shards"
    modes = list(results[0]["summary"].keys())

    def bpb(cat, mode, key="nll"):
        sel = [r for r in rows if r["cat"] == cat]
        return sum(r[key][mode] for r in sel) / (math.log(2) * sum(r["n_bytes"] for r in sel))

    primary = modes[0]
    cpp, py = bpb("github_cpp", primary), bpb("github_python", primary)
    has16 = bool(rows[0].get("nll_ue_bf16"))
    r0 = results[0]
    start_tok = r0["tokenizer"]["starts"][primary]
    pti, aeth = _sanity_refs()
    ref_repo = OFFICIAL.get(m["repo"], m["repo"])
    row = {
        "model": m["model"], "hf_repo": m["repo"], "revision": entry["spec"]["revision"],
        "release_date": m["release_date"], "date_basis": m["date_basis"],
        "hf_created_at": (entry.get("hf_created_at") or "")[:10],
        "checkpoint_kind": "base (doubt, see evidence)" if "DOUBT" in m.get("kind_evidence", "") else "base",
        "kind_evidence": m.get("kind_evidence", ""),
        "params_B": round(r0["params_B"], 2), "cpp_bpb": round(cpp, 5), "python_bpb": round(py, 5),
        "mean_bpb": round((cpp + py) / 2, 5),
        "n_cpp_files": sum(1 for r in rows if r["cat"] == "github_cpp"),
        "n_python_files": sum(1 for r in rows if r["cat"] == "github_python"),
        "window_tokens": r0["chunk"], "dtype": dtype_label(r0),
        "start_token": f"{primary}: {start_tok['token']} (id {start_tok['id']})",
        "gpus": f"{len(r0['gpus'])} x {r0['gpus'][0]} per shard, {len(results)} shard(s)",
        "docs_chunked": sum(1 for r in rows if r["n_chunks"] > 1), "total_tokens": sum(r["n_tok"] for r in rows),
        "cpp_bpb_ue_bf16": round(bpb("github_cpp", primary, "nll_ue_bf16"), 5) if has16 else "",
        "python_bpb_ue_bf16": round(bpb("github_python", primary, "nll_ue_bf16"), 5) if has16 else "",
        "alt_start": "", "alt_cpp_bpb": "", "alt_python_bpb": "", "alt_mean_bpb": "", "alt2_start": "",
        "alt2_mean_bpb": "", "marin_cpp_bpb": "", "marin_python_bpb": "",
        "pti_code_bpb": pti.get(ref_repo, ""), "pti_over_ours": "", "aether_code_bpb": aeth.get(ref_repo, ""),
        "remote_code": "yes" if r0.get("remote_code") else "no", "gated_repo": "yes" if r0.get("gated") else "no",
        "model_class": r0.get("model_class", ""),
        "torch": r0["versions"]["torch"], "transformers": r0["versions"]["transformers"], "run_tag": tag,
        "notes": "; ".join(x for x in (m.get("notes", ""), entry["spec"].get("row_note", "")) if x),
        "tokenizer_used": tokenizer_used(r0),
    }
    if row["pti_code_bpb"] != "":
        row["pti_over_ours"] = round(row["pti_code_bpb"] / row["mean_bpb"], 4)
    if len(modes) > 1:
        alt = modes[1]
        a_cpp, a_py = bpb("github_cpp", alt), bpb("github_python", alt)
        row.update({"alt_start": alt, "alt_cpp_bpb": round(a_cpp, 5), "alt_python_bpb": round(a_py, 5),
                    "alt_mean_bpb": round((a_cpp + a_py) / 2, 5)})
    if len(modes) > 2:
        alt = modes[2]
        row.update({"alt2_start": alt,
                    "alt2_mean_bpb": round((bpb("github_cpp", alt) + bpb("github_python", alt)) / 2, 5)})
    if ref_repo in MARIN:
        row.update({"marin_cpp_bpb": round(MARIN[ref_repo]["cpp"], 5),
                    "marin_python_bpb": round(MARIN[ref_repo]["python"], 5)})
    os.makedirs(PERFILE, exist_ok=True)
    slim = {"run_tag": tag, "model": m["model"], "hf_repo": m["repo"], "revision": entry["spec"]["revision"],
            "modes": modes, "chunk": r0["chunk"], "max_pos": r0["max_pos"], "tokenizer": r0["tokenizer"],
            "versions": r0["versions"], "gpus": r0["gpus"], "seconds": [res["seconds"] for res in results],
            "per_file": [{"row": r["row"], "cat": r["cat"], "n_bytes": r["n_bytes"], "n_tok": r["n_tok"],
                          "nll": {k: round(v, 4) for k, v in r["nll"].items()}}
                         for r in sorted(rows, key=lambda r: r["row"])]}
    json.dump(slim, open(os.path.join(PERFILE, tag.replace("@", "__") + ".json"), "w"))
    return row


INVALID = os.path.join(HERE, "invalid_runs.json")  # {run_tag: reason}: kept out of the CSV


VALIDATION_CSV = os.path.join(os.path.dirname(CSV_PATH), "modal_validation.csv")


def write_csv():
    """The scores CSV (CSV_PATH) feeds the figure. Runs tagged @validation (models already in Marin's table, scored only
    as a check) go to modal_validation.csv instead, together with the Gemma validation row."""
    rows = load_json(ROWS, {})
    bad = load_json(INVALID, {})
    ok = {t: r for t, r in rows.items() if t not in bad and "@dltest" not in t}
    for path, sel in ((CSV_PATH, [r for t, r in ok.items() if "@validation" not in t]),
                      (VALIDATION_CSV, [r for t, r in ok.items() if r.get("marin_cpp_bpb") not in ("", None)])):
        order = sorted(sel, key=lambda r: (r["release_date"], r["model"]))
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in order:
                w.writerow({k: r.get(k, "") for k in FIELDS})
        os.replace(tmp, path)


def _cmd_poll():
    st = load_json(STATE, {})
    rows = load_json(ROWS, {})
    pending = 0
    for tag, entry in st.items():
        if entry.get("collected") and tag in rows:
            continue
        results = []
        for c in entry["calls"]:
            if c["status"] == "done":
                res = None
                if c.get("result_cache") and os.path.exists(c["result_cache"]):
                    res = json.load(open(c["result_cache"]))
                if res is None:
                    res = read_volume_result(entry["spec"]["name"], c["shard"], entry["spec"]["n_shards"])
                if res is not None:
                    results.append(res)
                continue
            if c["status"] == "failed":
                continue
            try:
                res = modal.FunctionCall.from_id(c["call_id"]).get(timeout=0)
                c["status"] = "done"
                cache = os.path.join(HERE, "logs", f"result__{entry['spec']['name']}__shard{c['shard']}.json")
                json.dump(res, open(cache, "w"))  # local copy: remote-code runs do not write to the Volume
                c["result_cache"] = cache
                results.append(res)
            except TimeoutError:
                pending += 1
            except Exception as e:  # remote failure, or a result that cannot be unpickled here
                res = None
                if "Deserialization" in repr(e):
                    res = read_volume_result(entry["spec"]["name"], c["shard"], entry["spec"]["n_shards"])
                if res is not None:
                    c["status"] = "done"
                    results.append(res)
                else:
                    c["status"] = "failed"
                    c["error"] = repr(e)[:1500]
                    print(f"{tag} shard {c['shard']}: FAILED {c['error'][:500]}")
        if entry["calls"] and all(c["status"] == "done" for c in entry["calls"]) and len(results) == len(entry["calls"]):
            row = build_row(tag, entry, results)
            rows[tag] = row
            entry["collected"] = True
            save_json(ROWS, rows)
            write_csv()
            print(f"{tag}: collected  cpp={row['cpp_bpb']} python={row['python_bpb']} mean={row['mean_bpb']} "
                  f"alt({row['alt_start']})={row['alt_mean_bpb']} pti/ours={row['pti_over_ours']} "
                  f"chunked={row['docs_chunked']}")
        save_json(STATE, st)
    return pending


def _cmd_respawn(tag, shards):
    """Cancel the given shards of a run and start them again (same spec)."""
    st = load_json(STATE, {})
    entry = st[tag]
    f = fn(entry["fn"])
    for c in entry["calls"]:
        if c["shard"] in shards:
            try:
                modal.FunctionCall.from_id(c["call_id"]).cancel()
            except Exception as e:
                print("cancel:", repr(e)[:200])
            fc = f.spawn({**entry["spec"], "shard": c["shard"]})
            c.setdefault("previous", []).append(c["call_id"])
            c.update({"call_id": fc.object_id, "status": "running"})
            c.pop("error", None)
            print(f"{tag} shard {c['shard']}: respawned as {fc.object_id}")
    entry["collected"] = False
    save_json(STATE, st)


def cmd_poll():
    with state_lock():
        return _cmd_poll()


def cmd_respawn(tag, shards):
    with state_lock():
        return _cmd_respawn(tag, shards)


def cmd_status():
    st = load_json(STATE, {})
    for tag, e in st.items():
        print(f"{tag:28s}", "collected" if e.get("collected") else [c["status"] for c in e["calls"]], e["fn"],
              e["spawned_at"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        cmd_prep()
    elif cmd == "spawn":
        cmd_spawn(sys.argv[2:])
    elif cmd == "spawn_x":  # spawn_x KEY '{"tag": "...", "fn": "...", ...spec overrides}'
        cmd_spawn([sys.argv[2]], json.loads(sys.argv[3]))
    elif cmd == "respawn":  # respawn TAG SHARD [SHARD ...]
        cmd_respawn(sys.argv[2], [int(x) for x in sys.argv[3:]])
    elif cmd == "poll":
        print("pending calls:", cmd_poll())
    elif cmd == "rebuild":
        st = load_json(STATE, {})
        for e in st.values():
            e["collected"] = False
        save_json(STATE, st)
        save_json(ROWS, {})
        print("pending calls:", cmd_poll())
    elif cmd == "loop":
        deadline = time.time() + 60 * float(sys.argv[2] if len(sys.argv) > 2 else 240)
        idle = 0
        while time.time() < deadline:
            p = cmd_poll()
            print(time.strftime("%H:%M:%SZ", time.gmtime()), "pending calls:", p, flush=True)
            idle = idle + 1 if p == 0 else 0
            if idle >= 40:  # nothing pending for half an hour: stop
                break
            time.sleep(45)
    elif cmd == "invalidate":  # invalidate TAG "reason"
        with state_lock():
            bad = load_json(INVALID, {})
            bad[sys.argv[2]] = sys.argv[3]
            save_json(INVALID, bad)
            write_csv()
    elif cmd == "cancel":  # cancel TAG: stop its running calls and mark them failed
        with state_lock():
            st = load_json(STATE, {})
            for c in st[sys.argv[2]]["calls"]:
                if c["status"] == "running":
                    try:
                        modal.FunctionCall.from_id(c["call_id"]).cancel()
                    except Exception as e:
                        print("cancel:", repr(e)[:200])
                    c["status"] = "failed"
                    c["error"] = "cancelled by the operator: " + (sys.argv[3] if len(sys.argv) > 3 else "")
            save_json(STATE, st)
    elif cmd == "pipeline":  # pipeline KEY ['{"fn": ...}']: fetch the repo into the weights Volume, then spawn scoring
        key = sys.argv[2]
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        m = MODELS[key]
        info = hf_model_info(m["repo"])
        fetch = fn("fetch_repo_gated" if m.get("gated") else "fetch_repo")
        allow = None if m.get("all_files") else (m.get("allow_patterns") or DEFAULT_ALLOW)
        print(time.strftime("%H:%M:%SZ", time.gmtime()), f"{key}: fetching {m['repo']}@{info['sha'][:12]} into the weights Volume", flush=True)
        dest = extra.pop("dest", key)
        out = fetch.remote(m["repo"], info["sha"], allow, dest)
        save_json(os.path.join(HERE, "logs", f"fetch__{key}.json"), out)
        print(time.strftime("%H:%M:%SZ", time.gmtime()), f"{key}: fetched {out['GB']:.0f} GB in {out['seconds']:.0f}s, "
              f"{len(out['rounds'])} worker calls, missing={len(out['missing'])}", flush=True)
        if out["missing"]:
            sys.exit(1)
        cmd_spawn([key], {"force": True, "weights_dir": dest, **({"was_gated": True} if m.get("gated") else {}), **extra})
    elif cmd == "rmweights":  # rmweights DEST
        print(fn("weights_rm").remote(sys.argv[2]))
    elif cmd == "status":
        cmd_status()
