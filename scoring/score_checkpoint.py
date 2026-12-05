#!/usr/bin/env python3
"""Score one open-weight causal language model on 960 public code files, in bits per byte.

What is measured
  Text      The `content` column of the Hugging Face dataset Jellyfish042/UncheatableEval-2026-10 at a pinned
            revision: the github_cpp and github_python rows, minus 40 rows that the Marin project screened out
            (marin-community/marin, issue 12173). 470 C++ files and 490 Python files remain.
  Tokens    Each file is tokenised with add_special_tokens=False and one start token is put in front of it:
            the tokenizer's BOS, or its EOS when it declares no BOS. Every token of the file is predicted once.
  Tokenizer A repository can hold up to three descriptions of its tokenizer: the class transformers builds (hf),
            tokenizer.json (json) and a sentencepiece model, tokenizer.model (sentencepiece). They do not always
            agree, and a model scored with token ids it was not trained on looks much worse than it is: Llama 2 70B
            scores 0.47 bits per byte with the tokenizer transformers 5.26 builds for it and far lower with its own
            sentencepiece model. So all of them are run over every file first, and the script stops if they differ
            until --tokenizer says which one to use.
  Chunks    A file with more tokens than the chunk size (4,000, or the model's context length minus one if that is
            smaller) is cut into chunks, and every chunk starts again from the start token.
  Numerics  Weights in bfloat16, one sequence per forward pass, cross-entropy on float32 logits, summed in float64.
  Result    Bits per byte of a language = summed NLL in nats / (ln 2 x summed UTF-8 bytes of its files).
            The headline number is the plain mean of the C++ value and the Python value.

Example
  python score_checkpoint.py --repo google/gemma-4-31B \\
      --revision 5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89 --out gemma-4-31b.json

Packages: torch, transformers, accelerate, huggingface_hub, pyarrow, sentencepiece (requirements.txt lists the
versions used for the published numbers). For a gated repository, set HF_TOKEN in the environment or log in with the Hugging Face CLI.
"""

import argparse
import glob
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import get_token, hf_hub_download, snapshot_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASET = "Jellyfish042/UncheatableEval-2026-10"
DATASET_REVISION = "87a300906c15c2433c5285035042dabdcbec0725"
DATASET_FILE = "data/test-00000-of-00001.parquet"
DATASET_FILE_SHA256 = "bf8a59a3b4a248bfcb1af454594e83a39eee129340e049a11784a2536840748f"
DATASET_ROWS = 7500

# Zero-based row indices of the 7,500-row table that are left out. This is Marin's screen, taken from
# marin-community/marin issue 12173: 30 C++ rows and 10 Python rows.
EXCLUDED_ROWS = [
    4001, 4004, 4022, 4031, 4033, 4044, 4047, 4051, 4085, 4098, 4101, 4115, 4124, 4163, 4166, 4185, 4188, 4214,
    4241, 4244, 4249, 4272, 4358, 4363, 4370, 4393, 4424, 4433, 4441, 4481,
    6097, 6126, 6132, 6166, 6262, 6269, 6324, 6375, 6481, 6493,
]

# dataset category -> (short name, files left after the screen, their UTF-8 bytes in total)
LANGUAGES = {"github_cpp": ("cpp", 470, 2_252_924), "github_python": ("python", 490, 2_697_392)}
N_FILES = 960

# What is fetched from a model repository: weights, configuration and tokenizer files.
DOWNLOAD_PATTERNS = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "tokenizer*"]


def of_language(rows, category):
    return [r for r in rows if r["cat"] == category]


def load_files():
    """Download the pinned dataset file, check its SHA-256 and return the 960 files in row order."""
    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            sha.update(block)
    if sha.hexdigest() != DATASET_FILE_SHA256:
        raise SystemExit(f"{DATASET_FILE}: SHA-256 is {sha.hexdigest()}, expected {DATASET_FILE_SHA256}")

    table = pq.ParquetFile(path).read(columns=["category", "content"])
    categories = table.column("category").to_pylist()
    contents = table.column("content").to_pylist()
    assert len(categories) == DATASET_ROWS, len(categories)

    excluded = set(EXCLUDED_ROWS)
    files = [
        {"row": row, "cat": category, "text": text, "n_bytes": len(text.encode("utf-8"))}
        for row, (category, text) in enumerate(zip(categories, contents))
        if category in LANGUAGES and row not in excluded
    ]
    for category, (_, n_files, n_bytes) in LANGUAGES.items():
        chosen = of_language(files, category)
        assert len(chosen) == n_files, (category, len(chosen))
        assert sum(f["n_bytes"] for f in chosen) == n_bytes, category
    return files


def context_length(config):
    """The shortest context length that the model configuration declares, or None."""
    declared = [
        getattr(part, name, None)
        for part in (config, getattr(config, "text_config", None))
        for name in ("max_position_embeddings", "n_positions")
    ]
    declared = [v for v in declared if isinstance(v, int) and v > 0]
    return min(declared) if declared else None


def start_token(tokenizer, mode):
    """Resolve --start to (mode, token id). auto is BOS, or EOS when the tokenizer declares no BOS."""
    if mode == "auto":
        mode = "bos" if tokenizer.bos_token_id is not None else "eos"
    if mode == "newline":
        token_id = tokenizer.encode("\n", add_special_tokens=False)[-1]  # last id: some tokenizers put a space first
    else:
        token_id = tokenizer.bos_token_id if mode == "bos" else tokenizer.eos_token_id
    assert token_id is not None, f"the tokenizer declares no {mode} token"
    return mode, token_id


def tokenizer_encoders(path, tokenizer):
    """Every way the repository's files turn text into token ids: name -> function(text) -> list of ids."""
    encoders = {"hf": lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]}
    json_file = os.path.join(path, "tokenizer.json")
    if os.path.exists(json_file):
        own = Tokenizer.from_file(json_file)
        encoders["json"] = lambda text: own.encode(text, add_special_tokens=False).ids
    model_file = os.path.join(path, "tokenizer.model")
    if os.path.exists(model_file):
        try:
            import sentencepiece
        except ImportError:
            raise SystemExit("this repository ships tokenizer.model: install the sentencepiece package to check it")
        try:
            sp = sentencepiece.SentencePieceProcessor(model_file=model_file)
            encoders["sentencepiece"] = lambda text: list(sp.encode(text))
        except Exception as error:  # some repositories use the file name for another format
            print(f"note: tokenizer.model is not a sentencepiece model ({type(error).__name__}); not checked")
    return encoders


def choose_tokenizer(encoders, files, choice):
    """Tokenise every file with every encoder; return (name used, ids per file, agreement between encoders)."""
    ids = {name: [encode(f["text"]) for f in files] for name, encode in encoders.items()}
    names = list(ids)
    agreement = {f"{a} = {b}": sum(x == y for x, y in zip(ids[a], ids[b]))
                 for i, a in enumerate(names) for b in names[i + 1:]}
    if choice == "auto":
        if any(n != len(files) for n in agreement.values()):
            raise SystemExit(
                "The tokenizer descriptions in this repository do not give the same token ids on this text.\n"
                + "".join(f"  {pair}: identical on {n} of {len(files)} files\n" for pair, n in agreement.items())
                + "Find out which one the model was trained with and pass it with --tokenizer. For LLaMA-style\n"
                "repositories that ship tokenizer.model it is sentencepiece. When the class that transformers builds\n"
                "(hf) differs from the repository's tokenizer.json (json), the file is the one the developer shipped.")
        choice = "hf"
    elif choice not in ids:
        raise SystemExit(f"--tokenizer {choice}: this repository has no such tokenizer file "
                         f"(available: {', '.join(names)})")
    return choice, ids[choice], agreement


def logits_of(model, input_ids):
    try:
        return model(input_ids=input_ids, use_cache=False).logits
    except TypeError:  # repository code whose forward() takes no use_cache argument
        return model(input_ids=input_ids).logits


def score_file(model, ids, start_id, chunk, device):
    """NLL in nats of one tokenised file. Every token is predicted once; each chunk restarts from the start token."""
    nll = 0.0  # a Python float, so the sum is kept in float64
    for begin in range(0, len(ids), chunk):
        input_ids = torch.tensor([[start_id] + ids[begin : begin + chunk]], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = logits_of(model, input_ids)[0, :-1]  # position t predicts token t + 1
            targets = input_ids[0, 1:].to(logits.device)
            for s in range(0, logits.shape[0], 512):  # float32 cross-entropy, 512 positions at a time
                piece = F.cross_entropy(logits[s : s + 512].float(), targets[s : s + 512], reduction="sum")
                nll += piece.double().item()
    return nll


def summarise(per_file, mode, chunk):
    """Bits per byte of each language and their plain mean, from the per-file NLL in nats."""
    summary = {}
    for category, (name, _, _) in LANGUAGES.items():
        rows = of_language(per_file, category)
        if rows:
            nll, n_bytes = sum(r["nll"][mode] for r in rows), sum(r["n_bytes"] for r in rows)
            summary[f"{name}_bpb"] = nll / (math.log(2) * n_bytes)
        else:
            summary[f"{name}_bpb"] = None
        summary[f"n_{name}_files"] = len(rows)
    both = [summary["cpp_bpb"], summary["python_bpb"]]
    summary["mean_bpb"] = None if None in both else sum(both) / 2
    summary["complete"] = len(per_file) == N_FILES  # False for a shard or a --limit run
    summary["total_tokens"] = sum(r["n_tok"] for r in per_file)
    summary["docs_chunked"] = sum(1 for r in per_file if r["n_tok"] > chunk)
    return summary


def merge(paths):
    """Combine the results of the shards of one run (--shard) into one result."""
    parts = []
    for path in paths:
        with open(path) as f:
            parts.append(json.load(f))
    first = parts[0]
    for key in ("hf_repo", "revision", "modes", "chunk", "start_token"):
        assert all(part[key] == first[key] for part in parts), f"the parts differ in {key}"
    per_file = sorted((r for part in parts for r in part["per_file"]), key=lambda r: r["row"])
    assert len({r["row"] for r in per_file}) == len(per_file), "a file appears in more than one part"
    merged = {k: v for k, v in first.items() if k not in ("shard", "limit", "seconds", "per_file")}
    merged["summary"] = summarise(per_file, first["modes"][0], first["chunk"])
    merged["merged_from"] = [part["shard"] for part in parts]
    merged["per_file"] = per_file
    return merged


def report(result, out):
    """Write the result JSON and print the three numbers."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f)
    summary = result["summary"]
    show = lambda value: "n/a" if value is None else f"{value:.5f}"
    print(f"{result['hf_repo']} at {result['revision']}, start token {result['start_token']}")
    print(f"C++     {show(summary['cpp_bpb'])} bits per byte  ({summary['n_cpp_files']} files)")
    print(f"Python  {show(summary['python_bpb'])} bits per byte  ({summary['n_python_files']} files)")
    print(f"mean    {show(summary['mean_bpb'])} bits per byte")
    if not summary["complete"]:
        print(f"PARTIAL RUN: {len(result['per_file'])} of {N_FILES} files, not comparable with published numbers")
    print(f"written to {out}")


def parse_args():
    def shard(text):
        try:
            index, count = (int(x) for x in text.split("/"))
        except ValueError:
            index, count = -1, 0
        if not 0 <= index < count:
            raise argparse.ArgumentTypeError("use i/n with 0 <= i < n, for example 0/4")
        return index, count

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", help="Hugging Face model repository, for example google/gemma-4-31B")
    p.add_argument("--revision", help="commit hash of the repository (default: the head of the main branch; "
                   "the result records the hash that was used)")
    p.add_argument("--out", default="result.json", help="result file (default: result.json)")
    p.add_argument("--start", choices=["auto", "bos", "eos", "newline"], default="auto",
                   help="start token. auto (default): BOS, or EOS when the tokenizer declares no BOS. "
                   "newline: the token of a line break")
    p.add_argument("--chunk", type=int, default=4000,
                   help="most file tokens per forward pass (default 4000; lowered to the context length minus one "
                   "when the model's context is shorter)")
    p.add_argument("--device-map", default="auto",
                   help="where the model goes: auto (default) spreads it over all visible GPUs; cuda:0 and cpu "
                   "work too")
    p.add_argument("--gpu-fraction", type=float, default=0.90,
                   help="with --device-map auto, the share of each GPU's memory that weights may fill (default 0.90)")
    p.add_argument("--limit", type=int, help="score only the first N files of each language: a quick smoke test")
    p.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                   help="score only every n-th file, starting with file i (0 <= i < n). Run all n shards, on "
                   "different GPUs if you like, then combine them with --merge")
    p.add_argument("--merge", nargs="+", metavar="JSON", help="combine the result files of all shards into --out")
    p.add_argument("--tokenizer", choices=["auto", "hf", "json", "sentencepiece"], default="auto",
                   help="which description of the tokenizer to use: hf (the class transformers builds), json (the "
                   "repository's tokenizer.json) or sentencepiece (its tokenizer.model). auto (default): hf, after "
                   "checking on every file that all the descriptions present give the same token ids; if they do "
                   "not, the script stops and asks for a choice")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="WARNING: runs Python code from the model repository on this machine. Off by default. Needed "
                   "only when transformers has no class for the architecture. Use a machine or container that holds "
                   "no credentials; the script refuses to start while a Hugging Face token is available")
    args = p.parse_args()
    if not args.merge and not args.repo:
        p.error("--repo is required")
    return args


def main():
    args = parse_args()
    if args.merge:
        return report(merge(args.merge), args.out)
    if args.trust_remote_code and get_token() is not None:
        raise SystemExit("--trust-remote-code runs code from the model repository, and a Hugging Face token is "
                         "available here (HF_TOKEN or a saved login). Run it where there are no credentials.")
    t_start = time.time()

    # 1. The text: 960 files, or a part of them for --shard and --limit.
    shard, n_shards = args.shard
    files = load_files()[shard::n_shards]
    if args.limit:
        files = [f for category in LANGUAGES for f in of_language(files, category)[: args.limit]]

    # 2. The checkpoint. Old repositories hold pickled weights only (*.bin); those are fetched in a second step.
    patterns = DOWNLOAD_PATTERNS + (["*.py"] if args.trust_remote_code else [])
    path = snapshot_download(args.repo, revision=args.revision, allow_patterns=patterns)
    if not glob.glob(os.path.join(path, "*.safetensors")):
        path = snapshot_download(args.repo, revision=args.revision, allow_patterns=patterns + ["*.bin"])
    revision = os.path.basename(os.path.normpath(path))  # the snapshot folder is named after the commit hash
    t_downloaded = time.time()

    # 3. The tokenizer and the start token. (transformers may warn below that a file is longer than the model's
    # context. That is expected: step 6 cuts long files into chunks.)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=args.trust_remote_code)
    mode, start_id = start_token(tokenizer, args.start)
    used, file_ids, agreement = choose_tokenizer(tokenizer_encoders(path, tokenizer), files, args.tokenizer)
    assert all(ids and ids[0] != tokenizer.bos_token_id for ids in file_ids), "the tokenizer adds BOS on its own"
    tokenizer_info = {
        "class": type(tokenizer).__name__, "bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id,
        "bos_token": str(tokenizer.bos_token), "eos_token": str(tokenizer.eos_token),
        "starts": {mode: {"id": start_id, "token": str(tokenizer.convert_ids_to_tokens(start_id))}},
        "used": used,                           # hf, json or sentencepiece
        "files_with_identical_ids": agreement,  # for each pair of descriptions present in the repository
    }
    print(f"tokenizer: {used} ({type(tokenizer).__name__}); files with identical ids: {agreement or 'only one description'}",
          flush=True)

    # 4. The model, in bfloat16.
    load = {"dtype": torch.bfloat16, "device_map": args.device_map, "trust_remote_code": args.trust_remote_code}
    gpus = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if args.device_map == "auto" and gpus:
        load["max_memory"] = {i: f"{int(g.total_memory / 2**30 * args.gpu_fraction)}GiB" for i, g in enumerate(gpus)}
    model = AutoModelForCausalLM.from_pretrained(path, **load)
    model.eval()
    t_loaded = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    print(f"{args.repo} at {revision}: {type(model).__name__}, {n_params / 1e9:.2f}B parameters {param_dtypes}, "
          f"{len(gpus)} GPU(s)", flush=True)

    # 5. The chunk size: the start token and `chunk` file tokens must fit in the model's context.
    context = context_length(model.config)
    chunk = min(args.chunk, context - 1) if context else args.chunk
    start_label = f"{mode}: {tokenizer_info['starts'][mode]['token']} (id {start_id})"
    print(f"start token {start_label}; chunks of {chunk} tokens; context {context}", flush=True)

    # 6. Score every file.
    device = model.get_input_embeddings().weight.device
    per_file, n_tokens = [], 0
    for k, (f, ids) in enumerate(zip(files, file_ids), 1):
        nll = score_file(model, ids, start_id, chunk, device)
        assert math.isfinite(nll), f["row"]
        per_file.append({"row": f["row"], "cat": f["cat"], "n_bytes": f["n_bytes"], "n_tok": len(ids),
                         "nll": {mode: nll}})
        n_tokens += len(ids)
        if k % 40 == 0 or k == len(files):
            seconds = time.time() - t_loaded
            print(f"{k}/{len(files)} files, {n_tokens} tokens, {seconds:.0f} s ({n_tokens / seconds:.0f} tokens/s)",
                  flush=True)
    t_scored = time.time()

    versions = {name: importlib.metadata.version(name)
                for name in ("transformers", "tokenizers", "accelerate", "safetensors", "huggingface_hub", "pyarrow")}
    versions.update({"torch": str(torch.__version__), "python": platform.python_version()})
    report({
        "hf_repo": args.repo,
        "revision": revision,
        "dataset": {"repo": DATASET, "revision": DATASET_REVISION, "file": DATASET_FILE,
                    "sha256": DATASET_FILE_SHA256},
        "summary": summarise(per_file, mode, chunk),
        "start_token": start_label,
        "modes": [mode],
        "chunk": chunk,
        "max_pos": context,
        "model_class": type(model).__name__,
        "params_B": n_params / 1e9,
        "param_dtypes": param_dtypes,
        "dtype": "weights loaded with dtype bfloat16; cross-entropy in float32; sums in float64",
        "remote_code": args.trust_remote_code,
        "tokenizer": tokenizer_info,
        "versions": versions,
        "gpus": [f"{g.name} {g.total_memory / 2**30:.0f}GiB" for g in gpus],
        "shard": f"{shard}/{n_shards}",
        "limit": args.limit,
        "seconds": {"download": t_downloaded - t_start, "load": t_loaded - t_downloaded,
                    "score": t_scored - t_loaded},
        "per_file": per_file,
    }, args.out)


if __name__ == "__main__":
    main()
