"""Modal app: score open-weight base checkpoints on the 960 screened October-2026 UncheatableEval code files.

Protocol (see PROTOCOL_NOTES.md): the UncheatableEval evaluator's Hugging Face path, on Marin's screened file list.
  - text = the dataset's `content` column, categories github_cpp / github_python, minus Marin's 40 row indices
  - tokenise with add_special_tokens=False, split into chunks of `chunk` document tokens (default 4,000),
    put one start token in front of every chunk (native BOS; EOS when the tokenizer declares no BOS)
  - every document token is scored once; NLL summed over documents of a language
  - bits per byte = sum NLL / (ln 2 * sum of UTF-8 bytes of the documents); mean of the two languages
Weights are downloaded to the container's own disk and vanish with it; nothing is executed from a model repo.

Deploy:  modal deploy open_loss_app.py    (add -e NAME, or set MODAL_ENVIRONMENT, if your workspace has several)
"""

import hashlib
import json
import math
import time

import modal

APP_NAME = "open-loss-scoring"
VOL_NAME = "open-loss-scoring"
DATASET = "Jellyfish042/UncheatableEval-2026-10"
DATASET_REV = "87a300906c15c2433c5285035042dabdcbec0725"
PARQUET = "data/test-00000-of-00001.parquet"
PARQUET_SHA256 = "bf8a59a3b4a248bfcb1af454594e83a39eee129340e049a11784a2536840748f"
CATEGORIES = ("github_cpp", "github_python")
# zero-based row indices of the original 7,500-row table that Marin screened out (issue 12173)
EXCLUDE = [
    4001, 4004, 4022, 4031, 4033, 4044, 4047, 4051, 4085, 4098, 4101, 4115, 4124, 4163, 4166, 4185, 4188, 4214,
    4241, 4244, 4249, 4272, 4358, 4363, 4370, 4393, 4424, 4433, 4441, 4481,
    6097, 6126, 6132, 6166, 6262, 6269, 6324, 6375, 6481, 6493,
]
SUBSET_PATH = "/out/data/ue_2026_10_code960.json"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
wvol = modal.Volume.from_name("open-loss-weights", create_if_missing=True)  # weights of the largest models, deleted after scoring
hf_secret = modal.Secret.from_name("huggingface-secret")  # attached only to the gated-repo functions


def _token_env_names():
    """Names (never values) of environment variables that look like a Hugging Face token."""
    import os

    return sorted(k for k in os.environ if ("HF" in k.upper() or "HUGGING" in k.upper()) and "TOKEN" in k.upper())


def _ensure_token_env():
    """Make huggingface_hub see the token if the secret uses another variable name. Returns the name used."""
    import os

    if os.environ.get("HF_TOKEN"):
        return "HF_TOKEN"
    for k in _token_env_names():
        if os.environ.get(k):
            os.environ["HF_TOKEN"] = os.environ[k]
            return k
    return None

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch", "transformers", "accelerate", "safetensors", "huggingface_hub", "hf_transfer", "hf_xet",
        "pyarrow", "sentencepiece", "protobuf", "tiktoken", "numpy",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HOME": "/hf"})
    .apt_install("aria2")
)


def _quantiles(xs):
    xs = sorted(xs)
    n = len(xs)
    pick = lambda q: xs[min(n - 1, int(q * n))]
    return {"n": n, "min": xs[0], "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": xs[-1],
            "mean": sum(xs) / n}


@app.function(image=image, volumes={"/out": vol}, timeout=3600, cpu=4, memory=16384)
def prep_data(tokenizer_repos: list | None = None) -> dict:
    """Download the pinned parquet, check its SHA-256, build the 960-document subset, store it on the Volume."""
    import os

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=DATASET_REV)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    sha = h.hexdigest()
    pf = pq.ParquetFile(p)
    columns = pf.schema_arrow.names
    table = pf.read(columns=["content", "category", "date", "url"])
    cats = table.column("category").to_pylist()
    contents = table.column("content").to_pylist()
    dates = table.column("date").to_pylist()
    urls = table.column("url").to_pylist()
    n_rows = len(cats)

    cat_stats = {}
    for i, c in enumerate(cats):
        s = cat_stats.setdefault(c, {"count": 0, "first_row": i, "last_row": i})
        s["count"] += 1
        s["last_row"] = i

    excl = set(EXCLUDE)
    excl_cats = {}
    for i in EXCLUDE:
        excl_cats[cats[i]] = excl_cats.get(cats[i], 0) + 1

    docs = []
    for i, (c, text) in enumerate(zip(cats, contents)):
        if c in CATEGORIES and i not in excl:
            raw = text.encode("utf-8")
            docs.append({"row": i, "category": c, "content": text, "n_bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest(), "date": dates[i], "url": urls[i]})
    counts = {c: sum(1 for d in docs if d["category"] == c) for c in CATEGORIES}
    byte_totals = {c: sum(d["n_bytes"] for d in docs if d["category"] == c) for c in CATEGORIES}

    os.makedirs(os.path.dirname(SUBSET_PATH), exist_ok=True)
    with open(SUBSET_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False)
    vol.commit()

    out = {
        "parquet_sha256": sha, "sha256_matches_marin": sha == PARQUET_SHA256, "rows": n_rows, "columns": columns,
        "category_stats": cat_stats, "excluded_by_category": excl_cats, "selected_counts": counts,
        "selected_bytes": byte_totals,
        "bytes_per_doc": {c: _quantiles([d["n_bytes"] for d in docs if d["category"] == c]) for c in CATEGORIES},
        "date_range": {c: [min(d["date"] for d in docs if d["category"] == c),
                           max(d["date"] for d in docs if d["category"] == c)] for c in CATEGORIES},
        "subset_path": SUBSET_PATH, "subset_json_bytes": os.path.getsize(SUBSET_PATH),
        "subset_digest": hashlib.sha256("".join(d["sha256"] for d in docs).encode()).hexdigest(),
    }
    tok_stats = {}
    for repo in tokenizer_repos or []:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(repo)
            lens = [len(tok(d["content"], add_special_tokens=False)["input_ids"]) for d in docs]
            tok_stats[repo] = {**_quantiles(lens), "total": sum(lens), "over_4000": sum(1 for x in lens if x > 4000),
                               "over_4095": sum(1 for x in lens if x > 4095),
                               "over_2047": sum(1 for x in lens if x > 2047),
                               "bos": tok.bos_token_id, "eos": tok.eos_token_id}
        except Exception as e:  # report, do not fail the prep
            tok_stats[repo] = {"error": repr(e)[:300]}
    out["token_stats"] = tok_stats
    return out


@app.function(image=image, timeout=1800, cpu=2, memory=8192)
def check_support(repos: list) -> dict:
    """For each repo: does this transformers build know the architecture without remote code, and what
    does the tokenizer declare? Downloads config and tokenizer files only."""
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    out = {"transformers": str(transformers.__version__)}
    for repo in repos:
        r = {}
        try:
            path = snapshot_download(repo, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.py"])
            import os

            r["py_files"] = sorted(f for f in os.listdir(path) if f.endswith(".py"))
            try:
                cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
                r["config_class"] = type(cfg).__name__
                r["config_module"] = type(cfg).__module__
                try:
                    cls = AutoModelForCausalLM._model_mapping[type(cfg)]
                    r["causal_lm_class"] = getattr(cls, "__name__", str(cls))
                except Exception as e:
                    r["causal_lm_class"] = "NONE: " + repr(e)[:160]
                r["max_pos"] = getattr(cfg, "max_position_embeddings", None)
            except Exception as e:
                r["config_error"] = repr(e)[:400]
            try:
                tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
                ids = tok("int main() {}\n", add_special_tokens=False)["input_ids"]
                ids2 = tok("int main() {}\n")["input_ids"]
                r["tokenizer"] = {"class": type(tok).__name__, "bos": tok.bos_token_id, "eos": tok.eos_token_id,
                                  "bos_token": str(tok.bos_token), "eos_token": str(tok.eos_token),
                                  "default_adds_special": ids != ids2, "n_ids": len(ids),
                                  "newline_id": tok.encode("\n", add_special_tokens=False)[:3]}
            except Exception as e:
                r["tokenizer_error"] = repr(e)[:400]
        except Exception as e:
            r["download_error"] = repr(e)[:400]
        out[repo] = r
    return out


@app.function(image=image, secrets=[hf_secret], timeout=900, cpu=1, memory=2048)
def check_gated(repos: list) -> dict:
    """Can the token read each gated repo? Fetches config.json only. Reports variable NAMES, never values."""
    from huggingface_hub import hf_hub_download

    out = {"token_env_names": _token_env_names(), "token_var_used": _ensure_token_env(), "repos": {}}
    for repo in repos:
        try:
            p = hf_hub_download(repo, "config.json")
            with open(p) as f:
                cfg = json.load(f)
            out["repos"][repo] = {"access": True, "model_type": cfg.get("model_type"),
                                  "max_position_embeddings": cfg.get("max_position_embeddings")}
        except Exception as e:
            out["repos"][repo] = {"access": False, "error": type(e).__name__ + ": " + str(e)[:200]}
    return out


def _ranged_fetch(repo, rev, files, local, label, workers=48, chunk=64 << 20, verify=True):
    """Download weight files as many short ranged requests.

    Long-lived connections to the Hub's CDN are often throttled to a few MB/s part-way through, which leaves a
    slow tail. Here every request covers at most `chunk` bytes on a fresh connection; a request that crawls is
    dropped and its range goes back on the queue. Signed URLs are refreshed every ten minutes and never printed.
    Returns the list of files that failed (empty when all is well). SHA-256 is checked where the Hub publishes it.
    """
    import concurrent.futures
    import os
    import queue
    import threading

    import requests

    t0 = time.time()
    lock = threading.Lock()
    urls = {}

    def get_url(fn, force=False):
        with lock:
            u = urls.get(fn)
            if u is not None and not force and time.time() - u[1] < 600:
                return u[0]
        url, _ = _resolve_cdn_url(repo, rev, fn)
        with lock:
            urls[fn] = (url, time.time())
        return url

    tasks = queue.Queue()
    remaining = [0]
    total = 0
    for fn, size, sha in files:
        fp = os.path.join(local, fn)
        os.makedirs(os.path.dirname(fp) or ".", exist_ok=True)
        fd = os.open(fp, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        os.close(fd)
        for off in range(0, size, chunk):
            tasks.put((fn, off, min(chunk, size - off), size, 0))
            remaining[0] += 1
        total += size
    got_bytes = [0]
    failed = set()

    def worker():
        while True:
            with lock:
                if remaining[0] <= 0:
                    return
            try:
                fn, off, ln, size, tries = tasks.get(timeout=1)
            except queue.Empty:
                continue
            ok = False
            try:
                url = get_url(fn, force=(tries > 0 and tries % 4 == 0))
                with requests.get(url, headers={"Range": f"bytes={off}-{off + ln - 1}"}, stream=True,
                                  timeout=(10, 20)) as r:
                    if r.status_code == 206 or (r.status_code == 200 and off == 0 and ln == size):
                        fd = os.open(os.path.join(local, fn), os.O_WRONLY)
                        try:
                            pos, got, ts = off, 0, time.time()
                            for block in r.iter_content(1 << 20):
                                if got + len(block) > ln:
                                    block = block[: ln - got]
                                os.pwrite(fd, block, pos)
                                pos += len(block)
                                got += len(block)
                                el = time.time() - ts
                                if got >= ln or (el > 6 and got / el < 2e6):  # done, or crawling: drop it
                                    break
                        finally:
                            os.close(fd)
                        ok = got == ln
            except Exception:
                ok = False
            with lock:
                if ok:
                    got_bytes[0] += ln
                    remaining[0] -= 1
                elif tries >= 40:
                    failed.add(fn)
                    remaining[0] -= 1
                else:
                    tasks.put((fn, off, ln, size, tries + 1))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for th in threads:
        th.start()
    last = (time.time(), 0)
    while any(th.is_alive() for th in threads):
        time.sleep(15)
        now = time.time()
        rate = (got_bytes[0] - last[1]) / (now - last[0])
        last = (now, got_bytes[0])
        print(f"[{label}] downloaded {got_bytes[0] / 1e9:.1f} of {total / 1e9:.1f} GB after {now - t0:.0f}s "
              f"({rate / 1e6:.0f} MB/s)", flush=True)
    bad = set(failed)
    if verify:
        def check(item):
            fn, size, sha = item
            if fn in bad or not sha:
                return fn, fn not in bad
            h = hashlib.sha256()
            with open(os.path.join(local, fn), "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            return fn, h.hexdigest() == sha

        tv = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for fn, ok in ex.map(check, files):
                if not ok:
                    bad.add(fn)
        print(f"[{label}] SHA-256 checked for {sum(1 for f in files if f[2])} file(s) in {time.time() - tv:.0f}s, "
              f"{len(bad)} bad", flush=True)
    return sorted(bad)


def _download_repo(repo, rev, allow, name, shard, spec, t0):
    """Fetch a model repo into a plain local folder.

    The hub client fetches each file over one connection, and that connection is throttled to a few MB/s on many
    containers (measured 3 MB/s against 94 MB/s for sixteen ranged connections on the same file). Small files
    therefore go through the hub client and the weight files through aria2 with ranged connections on the signed
    CDN URLs. URLs are resolved in batches (they expire), kept in a temp file and never printed.
    """
    import fnmatch
    import os
    import subprocess
    import threading

    from huggingface_hub import HfApi, snapshot_download

    local = f"/weights/{name}"
    os.makedirs(local, exist_ok=True)
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    files = [(sib.rfilename, sib.size or 0, (sib.lfs or {}).get("sha256") if isinstance(sib.lfs, dict)
              else getattr(sib.lfs, "sha256", None)) for sib in info.siblings]
    if allow:
        files = [f for f in files if any(fnmatch.fnmatch(os.path.basename(f[0]), pat) or fnmatch.fnmatch(f[0], pat)
                                         for pat in allow)]
    big = [f for f in files if f[1] >= 64_000_000 and "/" not in f[0]]
    small = [f[0] for f in files if f[1] < 64_000_000]
    if small:
        snapshot_download(repo, revision=rev, allow_patterns=small, local_dir=local, max_workers=8)
    total = sum(f[1] for f in big)
    print(f"[{name}] shard {shard}: {len(big)} weight files, {total / 1e9:.1f} GB, plus {len(small)} small files",
          flush=True)

    label = f"{name}] [shard {shard}"
    todo = list(big)
    procs = int(spec.get("dl_procs", 6))
    for attempt in range(3):
        if not todo:
            break
        # several processes, each with its own pool of short ranged requests (one process tops out near 0.6 GB/s)
        groups = [todo[i::procs] for i in range(procs)]
        groups = [g for g in groups if g]
        import concurrent.futures
        import multiprocessing

        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(groups), mp_context=ctx) as ex:
            futs = [ex.submit(_ranged_fetch, repo, rev, g, local, f"{label}] [p{i}", 48) for i, g in enumerate(groups)]
            bad = set()
            for fu in futs:
                bad.update(fu.result())
        todo = [f for f in todo if f[0] in bad]
        if todo:
            print(f"[{name}] shard {shard}: {len(todo)} file(s) failed the check after pass {attempt + 1}", flush=True)
    if todo:
        raise RuntimeError(f"{len(todo)} weight file(s) could not be downloaded")
    print(f"[{name}] shard {shard}: download complete and verified", flush=True)
    return local


def _resolve_cdn_url(repo, rev, filename):
    """Signed CDN URL for one file (a temporary credential: never print it). Uses the token if one is present,
    and only towards huggingface.co itself."""
    import os
    from urllib.parse import urljoin, urlparse

    import requests

    url = f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
    size = 0
    for _ in range(6):
        host = urlparse(url).netloc
        headers = {}
        if host == "huggingface.co" and os.environ.get("HF_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
        r = requests.head(url, headers=headers, allow_redirects=False, timeout=30)
        size = int(r.headers.get("X-Linked-Size") or size or 0)
        if r.status_code in (301, 302, 303, 307, 308):
            url = urljoin(url, r.headers["Location"])
            if urlparse(url).netloc != "huggingface.co":
                return url, size
            continue
        r.raise_for_status()
        return url, size or int(r.headers.get("Content-Length") or 0)
    raise RuntimeError("too many redirects")


@app.function(image=image, secrets=[hf_secret], timeout=900, cpu=8, memory=16384)
def dl_test(repo: str, rev: str, filename: str, seconds: int = 40) -> dict:
    """Compare download speeds for one file: the hub client versus aria2 with 16 ranged connections."""
    import os
    import subprocess
    import threading
    from urllib.parse import urlparse

    from huggingface_hub import hf_hub_download

    _ensure_token_env()
    out = {}

    def du(path):
        tot = 0
        for dp, _, fns in os.walk(path):
            for fn in fns:
                fp = os.path.join(dp, fn)
                if not os.path.islink(fp):
                    try:
                        tot += os.path.getsize(fp)
                    except OSError:
                        pass
        return tot

    t = threading.Thread(target=lambda: hf_hub_download(repo, filename, revision=rev, cache_dir="/tmp/hubtest"),
                         daemon=True)
    t0 = time.time()
    t.start()
    time.sleep(seconds)
    out["hub_client_MB_s"] = round(du("/tmp/hubtest") / 1e6 / (time.time() - t0), 1)

    url, size = _resolve_cdn_url(repo, rev, filename)
    out["cdn_host"] = urlparse(url).netloc
    out["file_GB"] = round(size / 1e9, 2)
    os.makedirs("/tmp/aria", exist_ok=True)
    with open("/tmp/aria/in.txt", "w") as f:
        f.write(url + "\n  out=file.bin\n")
    t0 = time.time()
    p = subprocess.Popen(["aria2c", "-q", "-x", "16", "-s", "16", "-k", "32M", "--file-allocation=none",
                          "-d", "/tmp/aria", "-i", "/tmp/aria/in.txt"])
    time.sleep(seconds)
    out["aria2_x16_MB_s"] = round(du("/tmp/aria") / 1e6 / (time.time() - t0), 1)
    p.kill()
    return out


# ----------------------------------------------------------------------------------------------------------------
# Fetch-to-Volume. One container gets roughly 60 GB from the Hub at full speed and is then throttled to a few
# MB/s, so the largest repos are fetched by many small CPU containers in parallel, each taking a group of weight
# files of about 45 GB into the weights Volume, with SHA-256 checked against the Hub's metadata.
def _fetch_files_impl(repo: str, rev: str, files: list, dest: str) -> dict:
    import concurrent.futures
    import os
    import subprocess

    _ensure_token_env()
    t0 = time.time()
    final = f"/w/{dest}"
    os.makedirs(final, exist_ok=True)
    local = "/tmp/dl"
    os.makedirs(local, exist_ok=True)
    bad = set(_ranged_fetch(repo, rev, [tuple(f) for f in files], local, f"fetch {dest}", workers=32))
    res = {f[0]: f[0] not in bad for f in files}
    stalled = False
    import shutil

    for fn, ok in res.items():
        if ok:
            shutil.copyfile(os.path.join(local, fn), os.path.join(final, fn))
    wvol.commit()
    done = [f for f in files if res[f[0]]]
    left = [f for f in files if not res[f[0]]]
    return {"done": [f[0] for f in done], "left": left, "GB": sum(f[1] for f in done) / 1e9,
            "seconds": time.time() - t0, "stalled": stalled}


FETCH = dict(image=image, volumes={"/w": wvol}, timeout=3600, cpu=4, memory=8192)


@app.function(**FETCH)
def fetch_files(repo: str, rev: str, files: list, dest: str) -> dict:
    return _fetch_files_impl(repo, rev, files, dest)


@app.function(secrets=[hf_secret], **FETCH)
def fetch_files_gated(repo: str, rev: str, files: list, dest: str) -> dict:
    return _fetch_files_impl(repo, rev, files, dest)


def _fetch_repo_impl(repo, rev, allow, dest, worker, group_gb=45.0, rounds=10):
    import fnmatch
    import os

    from huggingface_hub import HfApi, snapshot_download

    _ensure_token_env()
    t0 = time.time()
    local = f"/w/{dest}"
    os.makedirs(local, exist_ok=True)
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    files = []
    for sib in info.siblings:
        lfs = sib.lfs
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        files.append([sib.rfilename, sib.size or 0, sha])
    if allow:
        files = [f for f in files if any(fnmatch.fnmatch(os.path.basename(f[0]), pat) or fnmatch.fnmatch(f[0], pat)
                                         for pat in allow)]
    big = [f for f in files if f[1] >= 64_000_000 and "/" not in f[0]]
    small = [f[0] for f in files if f[1] < 64_000_000]
    if small:
        snapshot_download(repo, revision=rev, allow_patterns=small, local_dir=local, max_workers=8)
    wvol.commit()
    left = [f for f in big if not (os.path.exists(os.path.join(local, f[0]))
                                   and os.path.getsize(os.path.join(local, f[0])) == f[1])]
    log = []
    for rnd in range(rounds):
        if not left:
            break
        groups, cur, cur_gb = [], [], 0.0
        for f in sorted(left, key=lambda x: x[0]):
            if cur and cur_gb + f[1] / 1e9 > group_gb:
                groups.append(cur)
                cur, cur_gb = [], 0.0
            cur.append(f)
            cur_gb += f[1] / 1e9
        if cur:
            groups.append(cur)
        print(f"[fetch {dest}] round {rnd + 1}: {len(left)} files, {sum(f[1] for f in left) / 1e9:.0f} GB "
              f"in {len(groups)} groups", flush=True)
        results = list(worker.starmap([(repo, rev, g, dest) for g in groups], return_exceptions=True))
        nxt = []
        for g, r in zip(groups, results):
            if isinstance(r, Exception):
                nxt.extend(g)
                log.append({"round": rnd + 1, "error": repr(r)[:200]})
            else:
                nxt.extend(r["left"])
                log.append({"round": rnd + 1, "GB": round(r["GB"], 1), "seconds": round(r["seconds"]),
                            "stalled": r["stalled"], "left": len(r["left"])})
        left = nxt
    wvol.reload()
    missing = [f[0] for f in big if not (os.path.exists(os.path.join(local, f[0]))
                                         and os.path.getsize(os.path.join(local, f[0])) == f[1])]
    return {"dest": dest, "repo": repo, "rev": rev, "weight_files": len(big), "small_files": len(small),
            "GB": sum(f[1] for f in big) / 1e9, "missing": missing, "seconds": time.time() - t0,
            "rounds": log, "sha256_checked": sum(1 for f in big if f[2])}


@app.function(image=image, volumes={"/w": wvol}, timeout=3 * 3600, cpu=2, memory=4096)
def fetch_repo(repo: str, rev: str, allow: list | None, dest: str) -> dict:
    return _fetch_repo_impl(repo, rev, allow, dest, fetch_files)


@app.function(image=image, volumes={"/w": wvol}, secrets=[hf_secret], timeout=3 * 3600, cpu=2, memory=4096)
def fetch_repo_gated(repo: str, rev: str, allow: list | None, dest: str) -> dict:
    return _fetch_repo_impl(repo, rev, allow, dest, fetch_files_gated)


@app.function(image=image, volumes={"/w": wvol}, timeout=1800, cpu=2, memory=4096)
def weights_rm(dest: str) -> dict:
    """Delete a scored model's weights from the weights Volume."""
    import os
    import shutil

    p = f"/w/{dest}"
    existed = os.path.exists(p)
    if existed:
        shutil.rmtree(p)
        wvol.commit()
    return {"dest": dest, "removed": existed, "left": sorted(os.listdir("/w"))}


def _copy_from_volume(weights_dir, name, shard):
    """Copy a model folder from the weights Volume to the container's own disk (parallel), return the local path."""
    import concurrent.futures
    import os
    import shutil

    src, dst = f"/w/{weights_dir}", f"/weights/{name}"
    try:  # a reused warm container still sees the Volume as it was when the container started
        wvol.reload()
    except Exception as e:
        print(f"[{name}] shard {shard}: could not reload the weights Volume ({e!r})", flush=True)
    files = []
    for dp, _, fns in os.walk(src):
        for fn in fns:
            fp = os.path.join(dp, fn)
            files.append((fp, os.path.join(dst, os.path.relpath(fp, src)), os.path.getsize(fp)))
    total = sum(f[2] for f in files)
    t0 = time.time()
    done_bytes = [0]

    def cp(item):
        a, b, size = item
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b)
        done_bytes[0] += size
        return size

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        last = time.time()
        for _ in ex.map(cp, sorted(files, key=lambda f: -f[2])):
            if time.time() - last > 30:
                last = time.time()
                print(f"[{name}] shard {shard}: copied {done_bytes[0] / 1e9:.0f} of {total / 1e9:.0f} GB from the Volume "
                      f"after {time.time() - t0:.0f}s", flush=True)
    print(f"[{name}] shard {shard}: copied {total / 1e9:.0f} GB from the Volume in {time.time() - t0:.0f}s", flush=True)
    return dst


@app.function(image=image, volumes={"/out": vol.read_only()}, timeout=1800, cpu=4, memory=8192)
def check_tokenizers(repos: list, n_docs: int = 60) -> dict:
    """Does AutoTokenizer (this transformers build) produce the same ids as the repo's own tokenizer.json?"""
    import os

    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    with open(SUBSET_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    step = max(1, len(docs) // n_docs)
    sample = [d["content"] for d in docs[::step]][:n_docs]
    out = {}
    for repo in repos:
        r = {}
        try:
            path = snapshot_download(repo, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "tokenizer*"])
            tj = os.path.join(path, "tokenizer.json")
            r["has_tokenizer_json"] = os.path.exists(tj)
            try:
                tok = AutoTokenizer.from_pretrained(path)
                r["auto_class"] = type(tok).__name__
                a = [tok(t, add_special_tokens=False)["input_ids"] for t in sample]
                r["auto_tokens"] = sum(len(x) for x in a)
            except Exception as e:
                a = None
                r["auto_error"] = repr(e)[:200]
            if r["has_tokenizer_json"]:
                tk = Tokenizer.from_file(tj)
                b = [tk.encode(t, add_special_tokens=False).ids for t in sample]
                r["json_tokens"] = sum(len(x) for x in b)
                if a is not None:
                    r["docs_identical"] = sum(1 for x, y in zip(a, b) if x == y)
                    r["docs"] = len(sample)
        except Exception as e:
            r["error"] = repr(e)[:200]
        out[repo] = r
    return out


def _score_impl(spec: dict) -> dict:
    import os

    if spec.get("cuda_alloc_conf"):  # e.g. "expandable_segments:True"; has to be set before torch touches CUDA
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = spec["cuda_alloc_conf"]

    import torch
    import torch.nn.functional as F
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    name, repo, rev = spec["name"], spec["repo"], spec.get("revision")
    shard, n_shards = int(spec.get("shard", 0)), int(spec.get("n_shards", 1))
    trc = bool(spec.get("trust_remote_code"))
    if trc:  # repository code runs here: this container must hold no token
        assert not _token_env_names(), "remote code must not run in a container that holds a token"
    if spec.get("gated"):
        assert not trc
        _ensure_token_env()
    if not spec.get("no_volume_write"):
        vol.reload()
    with open(SUBSET_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    assert len(docs) == 960, len(docs)
    my_docs = [d for k, d in enumerate(docs) if k % n_shards == shard]
    if spec.get("limit"):
        my_docs = my_docs[: int(spec["limit"])]

    allow = spec.get("allow_patterns") or ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "tokenizer*"]

    if spec.get("weights_dir"):
        path = _copy_from_volume(spec["weights_dir"], name, shard)
    else:
        try:
            path = _download_repo(repo, rev, allow, name, shard, spec, t0)
        except Exception as e:
            print(f"[{name}] ranged download failed ({type(e).__name__}: {str(e)[:200]}); falling back to the hub client",
                  flush=True)
            path = snapshot_download(repo, revision=rev, allow_patterns=allow, max_workers=8)
    t_dl = time.time()
    size_gb = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(path) for fn in fns) / 1e9
    print(f"[{name}] downloaded {size_gb:.1f} GB in {t_dl - t0:.0f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
    n_gpu = torch.cuda.device_count()
    gpus = [torch.cuda.get_device_properties(i) for i in range(n_gpu)]
    max_memory = {i: f"{int(g.total_memory / 2**30 * float(spec.get('mem_frac', 0.90)))}GiB" for i, g in enumerate(gpus)}
    kw = dict(device_map="auto", max_memory=max_memory, low_cpu_mem_usage=True, trust_remote_code=trc)
    if spec.get("attn"):
        kw["attn_implementation"] = spec["attn"]
    kw.update(spec.get("model_kwargs") or {})  # e.g. {"use_mamba_kernels": False} for Jamba
    if int(transformers.__version__.split(".")[0]) < 5:  # the older image used for first-generation Qwen code
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    t_load = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    print(f"[{name}] loaded {n_params / 1e9:.2f}B params ({param_dtypes}) on {n_gpu} GPU(s) in {t_load - t_dl:.0f}s",
          flush=True)

    cfg = model.config
    max_pos = None
    for c in (cfg, getattr(cfg, "text_config", None)):
        for attr in ("max_position_embeddings", "n_positions"):
            v = getattr(c, attr, None) if c is not None else None
            if isinstance(v, int) and v > 0:
                max_pos = v if max_pos is None else min(max_pos, v)
    chunk = int(spec.get("chunk", 4000))
    if max_pos and max_pos < chunk + 1:
        chunk = max_pos - 1

    def resolve(mode):
        if mode == "auto":
            mode = "bos" if tok.bos_token_id is not None else "eos"
        if mode == "bos":
            return mode, tok.bos_token_id
        if mode == "eos":
            return mode, tok.eos_token_id
        if mode == "newline":
            return mode, tok.encode("\n", add_special_tokens=False)[0]
        if mode.startswith("id:"):
            return mode, int(mode[3:])
        if mode.startswith("prefix:"):  # several start tokens, e.g. "prefix:[gMASK]<sop>" (Marin's rule for GLM)
            return mode, list(tok.encode(mode[7:], add_special_tokens=False))
        raise ValueError(mode)

    starts = [resolve(m) for m in (spec.get("starts") or ["auto"])]
    for m, sid in starts:
        assert sid is not None and sid != [], f"start mode {m} has no token id"
    probe = "int main() { return 0; }"
    ids_plain = tok(probe, add_special_tokens=False)["input_ids"]
    ids_default = tok(probe)["input_ids"]
    tokenizer_info = {
        "class": type(tok).__name__, "bos": tok.bos_token_id, "eos": tok.eos_token_id,
        "bos_token": str(tok.bos_token), "eos_token": str(tok.eos_token),
        "default_adds_special": ids_plain != ids_default,
        "plain_starts_with_bos": bool(ids_plain) and ids_plain[0] == tok.bos_token_id,
        "starts": {m: {"id": sid, "token": (lambda t: t if isinstance(t, str) else str(t))(tok.convert_ids_to_tokens(sid))}
                   for m, sid in starts},
    }
    assert not tokenizer_info["plain_starts_with_bos"], "tokenizer adds BOS even with add_special_tokens=False"

    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    tj = os.path.join(path, "tokenizer.json")
    tokenizer_info["tokenizer_json_used"] = False
    if os.path.exists(tj):
        from tokenizers import Tokenizer

        tk_json = Tokenizer.from_file(tj)
        probe_docs = [d["content"] for d in my_docs[:8]]
        same = sum(1 for t in probe_docs if encode(t) == tk_json.encode(t, add_special_tokens=False).ids)
        tokenizer_info["tokenizer_json_agrees_on_8_docs"] = same
        if spec.get("use_tokenizer_json"):
            encode = lambda text: tk_json.encode(text, add_special_tokens=False).ids
            tokenizer_info["tokenizer_json_used"] = True
    tokenizer_info["encoder"] = "tokenizer.json (tokenizers library)" if tokenizer_info["tokenizer_json_used"] \
        else f"AutoTokenizer ({type(tok).__name__})"
    sp_file = os.path.join(path, "tokenizer.model")
    if os.path.exists(sp_file):
        try:
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=sp_file)
        except Exception as e:  # not a sentencepiece model
            sp = None
            assert not spec.get("use_sentencepiece"), f"tokenizer.model is not a sentencepiece model: {e!r}"
        if sp is not None:
            auto_encode = encode
            tokenizer_info["sentencepiece_agrees_on_8_docs"] = sum(
                1 for d in my_docs[:8] if auto_encode(d["content"]) == sp.encode(d["content"]))
            if spec.get("use_sentencepiece"):  # the ids the network was trained with; no BOS or EOS added
                encode = lambda text: sp.encode(text)
                tokenizer_info["encoder"] = "sentencepiece (the repo's tokenizer.model)"
    else:
        assert not spec.get("use_sentencepiece"), "the repo has no tokenizer.model"
    emb_dev = model.get_input_embeddings().weight.device
    emulate = bool(spec.get("emulate_ue_bf16", True))
    use_cache_kw = True
    rows = []
    t_score0 = time.time()
    tok_total = 0
    for k, d in enumerate(my_docs):
        ids = encode(d["content"])
        assert len(ids) > 1, d["row"]
        rec = {"row": d["row"], "cat": d["category"], "n_bytes": d["n_bytes"], "n_tok": len(ids),
               "n_chunks": (len(ids) + chunk - 1) // chunk, "nll": {}, "nll_ue_bf16": {}}
        for mode, sid in starts:
            nll = 0.0
            nll16 = 0.0
            pre = sid if isinstance(sid, list) else [sid]  # start token(s); never scored
            for b in range(0, len(ids), chunk):
                inp = torch.tensor([pre + ids[b:b + chunk]], dtype=torch.long, device=emb_dev)
                with torch.inference_mode():
                    if use_cache_kw:
                        try:
                            logits = model(input_ids=inp, use_cache=False).logits
                        except TypeError:
                            use_cache_kw = False
                            logits = model(input_ids=inp).logits
                    else:
                        logits = model(input_ids=inp).logits
                    lg = logits[0, len(pre) - 1:-1]
                    tgt = inp[0, len(pre):].to(lg.device)
                    for s in range(0, lg.shape[0], 512):
                        nll += F.cross_entropy(lg[s:s + 512].float(), tgt[s:s + 512], reduction="sum").double().item()
                    if emulate:  # the UncheatableEval evaluator's exact operation (cross-entropy and sum in bfloat16)
                        nll16 += F.cross_entropy(lg.to(torch.bfloat16), tgt, reduction="none").sum().item()
                    del logits, lg
            assert math.isfinite(nll), (d["row"], mode)
            rec["nll"][mode] = nll
            if emulate:
                rec["nll_ue_bf16"][mode] = nll16
        rows.append(rec)
        tok_total += len(ids)
        if (k + 1) % 40 == 0 or k + 1 == len(my_docs):
            el = time.time() - t_score0
            print(f"[{name}] shard {shard}/{n_shards}: {k + 1}/{len(my_docs)} docs, {tok_total} tok, {el:.0f}s "
                  f"({tok_total / max(el, 1e-9):.0f} tok/s)", flush=True)
    t_end = time.time()

    def bpb(cat, mode, key="nll"):
        sel = [r for r in rows if r["cat"] == cat]
        nb = sum(r["n_bytes"] for r in sel)
        return (sum(r[key][mode] for r in sel) / (math.log(2) * nb)) if nb else None

    summary = {}
    for mode, sid in starts:
        summary[mode] = {"cpp_bpb": bpb("github_cpp", mode), "python_bpb": bpb("github_python", mode)}
        if emulate:
            summary[mode].update({"cpp_bpb_ue_bf16": bpb("github_cpp", mode, "nll_ue_bf16"),
                                  "python_bpb_ue_bf16": bpb("github_python", mode, "nll_ue_bf16")})
    result = {
        "name": name, "repo": repo, "revision": rev, "snapshot_path": path, "shard": shard, "n_shards": n_shards,
        "n_docs": len(rows), "n_cpp": sum(1 for r in rows if r["cat"] == "github_cpp"),
        "n_python": sum(1 for r in rows if r["cat"] == "github_python"), "chunk": chunk, "max_pos": max_pos,
        "docs_chunked": sum(1 for r in rows if r["n_chunks"] > 1), "max_tokens": max(r["n_tok"] for r in rows),
        "total_tokens": tok_total, "dtype": "bfloat16 weights; cross-entropy in float32", "param_dtypes": param_dtypes,
        "params_B": n_params / 1e9, "weights_GB": size_gb, "tokenizer": tokenizer_info,
        "gpus": [f"{g.name} {g.total_memory / 2**30:.0f}GiB" for g in gpus],
        "hf_device_map_devices": sorted({str(v) for v in getattr(model, "hf_device_map", {}).values()}),
        "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
        "remote_code": trc, "gated": bool(spec.get("gated") or spec.get("was_gated")),
        "model_class": type(model).__name__,
        "seconds": {"download": t_dl - t0, "load": t_load - t_dl, "score": t_end - t_score0, "total": t_end - t0},
        "summary": summary, "per_file": rows,
    }
    if not spec.get("no_volume_write"):
        os.makedirs("/out/results", exist_ok=True)
        with open(f"/out/results/{name}__shard{shard}of{n_shards}.json", "w") as f:
            json.dump(result, f)
        vol.commit()
    print(f"[{name}] shard {shard}/{n_shards} done: {json.dumps(summary)}", flush=True)
    return result


COMMON = dict(image=image, volumes={"/out": vol, "/w": wvol.read_only()}, timeout=6 * 3600, cpu=8, memory=24 * 1024,
              retries=modal.Retries(max_retries=10, backoff_coefficient=1.0, initial_delay=5.0))


@app.function(gpu="H100", **COMMON)
def score_h100x1(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200", **COMMON)
def score_h200x1(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:2", **COMMON)
def score_h200x2(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:3", **COMMON)
def score_h200x3(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:4", **COMMON)
def score_h200x4(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H100:3", **COMMON)
def score_h100x3(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H100:4", **COMMON)
def score_h100x4(spec: dict) -> dict:
    return _score_impl(spec)


BIG = {**COMMON, "ephemeral_disk": 900_000}    # MiB
HUGE = {**COMMON, "ephemeral_disk": 1_400_000}  # MiB
GATED = {**COMMON, "secrets": [hf_secret]}
RC = {**COMMON, "volumes": {"/out": vol.read_only(), "/w": wvol.read_only()}}  # remote code: no token, Volumes read-only


@app.function(gpu="H200:5", **BIG)
def score_h200x5(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:6", **BIG)
def score_h200x6(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:8", **HUGE)
def score_h200x8(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="B200:8", **HUGE)
def score_b200x8(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="B200:5", **HUGE)
def score_b200x5(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:6", **HUGE)
def score_h200x6_big(spec: dict) -> dict:
    return _score_impl(spec)


@app.function(gpu="H200:2", **GATED)
def score_gated_h200x2(spec: dict) -> dict:
    return _score_impl({**spec, "gated": True, "trust_remote_code": False})


@app.function(gpu="H200:4", **{**GATED, "ephemeral_disk": 700_000})
def score_gated_h200x4(spec: dict) -> dict:
    return _score_impl({**spec, "gated": True, "trust_remote_code": False})


@app.function(gpu="H200:8", **{**GATED, "ephemeral_disk": 1_400_000})
def score_gated_h200x8(spec: dict) -> dict:
    return _score_impl({**spec, "gated": True, "trust_remote_code": False})


@app.function(gpu="H200:2", **RC)
def score_rc_h200x2(spec: dict) -> dict:
    return _score_impl({**spec, "trust_remote_code": True, "no_volume_write": True, "gated": False})


@app.function(gpu="H200:4", **{**RC, "ephemeral_disk": 700_000})
def score_rc_h200x4(spec: dict) -> dict:
    return _score_impl({**spec, "trust_remote_code": True, "no_volume_write": True, "gated": False})


rc_old_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1", "transformers==4.37.2", "accelerate==0.30.1", "safetensors", "huggingface_hub<1.0",
        "tiktoken", "einops", "scipy", "transformers_stream_generator==0.0.4", "sentencepiece", "protobuf",
        "numpy<2", "requests",
    )
    .env({"TOKENIZERS_PARALLELISM": "false", "HF_HOME": "/hf"})
)


@app.function(gpu="H200:2", **{**RC, "image": rc_old_image})
def score_rc_old_h200x2(spec: dict) -> dict:
    """Repository code that needs transformers 4.3x (first-generation Qwen). Same scorer, same rules as score_rc_*."""
    return _score_impl({**spec, "trust_remote_code": True, "no_volume_write": True, "gated": False})


# ----------------------------------------------------------------------------------------------------------------
# ERNIE 5.5 Flash Base: transformers has no class for it and the repo ships no code. The model card's route is
# vLLM 0.32.0 with Baidu's plugin (third-party code), so this runs in its own image, with no token and the
# results Volume mounted read-only. Scores come from the server's prompt_logprobs.
VLLM_ERNIE_COMMIT = "ba322a5634f91d3e6f96ae711df72ddaf3c38b6e"
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("vllm==0.32.0")
    .pip_install(f"git+https://github.com/baidu/vLLM-ERNIE.git@{VLLM_ERNIE_COMMIT}")
    .pip_install("hf_xet", "requests")
    .apt_install("aria2")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/hf", "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
          "TOKENIZERS_PARALLELISM": "false"})
)


def _score_vllm_impl(spec: dict) -> dict:
    import concurrent.futures
    import os
    import subprocess
    import threading

    import requests
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    assert not _token_env_names(), "third-party serving code must not run in a container that holds a token"
    t0 = time.time()
    name, repo, rev = spec["name"], spec["repo"], spec.get("revision")
    shard, n_shards = int(spec.get("shard", 0)), int(spec.get("n_shards", 1))
    with open(SUBSET_PATH, encoding="utf-8") as f:
        docs = json.load(f)
    assert len(docs) == 960
    my_docs = [d for k, d in enumerate(docs) if k % n_shards == shard]
    if spec.get("limit"):
        my_docs = my_docs[: int(spec["limit"])]

    if spec.get("weights_dir"):
        path = _copy_from_volume(spec["weights_dir"], name, shard)
    else:
        path = _download_repo(repo, rev, None, name, shard, spec, t0)
    t_dl = time.time()

    gpu_lines = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip().splitlines()
    n_gpu = len(gpu_lines)
    port = 8000
    cmd = ["vllm", "serve", path, "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(port),
           "--data-parallel-size", str(spec.get("dp", n_gpu)), "--enable-expert-parallel",
           "--max-model-len", str(spec.get("max_model_len", 8192)),
           "--gpu-memory-utilization", str(spec.get("gpu_util", 0.93))] + list(spec.get("serve_args", []))
    print(f"[{name}] starting: {' '.join(cmd)}", flush=True)
    logf = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)

    def tail(n=40):
        try:
            with open("/tmp/vllm.log", errors="replace") as fh:
                return "".join(fh.readlines()[-n:])
        except OSError:
            return ""

    deadline = time.time() + 3600
    last_print = 0
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with code {proc.returncode}:\n" + tail(60)[-6000:])
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                break
        except Exception:
            pass
        if time.time() > deadline:
            proc.kill()
            raise RuntimeError("vllm not ready after an hour:\n" + tail(60)[-6000:])
        if time.time() - last_print > 90:
            last_print = time.time()
            print(f"[{name}] waiting for the server ({time.time() - t_dl:.0f}s) | " + tail(2).strip()[-300:], flush=True)
        time.sleep(10)
    t_load = time.time()
    print(f"[{name}] server ready after {t_load - t_dl:.0f}s", flush=True)

    tk = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    with open(os.path.join(path, "tokenizer_config.json")) as fh:
        tcfg = json.load(fh)

    def tok_str(v):
        return v.get("content") if isinstance(v, dict) else v

    bos_s, eos_s = tok_str(tcfg.get("bos_token")), tok_str(tcfg.get("eos_token"))
    bos_id = tk.token_to_id(bos_s) if bos_s else None
    eos_id = tk.token_to_id(eos_s) if eos_s else None

    def resolve(mode):
        if mode == "auto":
            mode = "bos" if bos_id is not None else "eos"
        if mode == "bos":
            return mode, bos_id
        if mode == "eos":
            return mode, eos_id
        if mode == "newline":
            return mode, tk.encode("\n", add_special_tokens=False).ids[0]
        raise ValueError(mode)

    starts = [resolve(m) for m in (spec.get("starts") or ["auto"])]
    for m, sid in starts:
        assert sid is not None, m
    sess = requests.Session()

    def score(ids):
        body = {"model": "m", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1,
                "add_special_tokens": False}
        for attempt in range(4):
            r = sess.post(f"http://127.0.0.1:{port}/v1/completions", json=body, timeout=1800)
            if r.status_code == 200:
                break
            time.sleep(3)
        if r.status_code != 200:
            raise RuntimeError(f"completions {r.status_code}: {r.text[:500]}")
        pl = r.json()["choices"][0]["prompt_logprobs"]
        assert len(pl) == len(ids), (len(pl), len(ids))
        nll = 0.0
        for i in range(1, len(ids)):
            ent = pl[i].get(str(ids[i]))
            assert ent is not None, f"no logprob for the actual token at position {i}"
            nll -= float(ent["logprob"])
        return nll

    def work(d):
        ids = tk.encode(d["content"], add_special_tokens=False).ids
        rec = {"row": d["row"], "cat": d["category"], "n_bytes": d["n_bytes"], "n_tok": len(ids), "n_chunks": 1,
               "nll": {}, "nll_ue_bf16": {}}
        for mode, sid in starts:
            rec["nll"][mode] = score([sid] + ids)
        return rec

    t_score0 = time.time()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(spec.get("workers", 16))) as ex:
        for k, rec in enumerate(ex.map(work, my_docs)):
            rows.append(rec)
            if (k + 1) % 40 == 0 or k + 1 == len(my_docs):
                print(f"[{name}] shard {shard}/{n_shards}: {k + 1}/{len(my_docs)} docs, {time.time() - t_score0:.0f}s",
                      flush=True)
    t_end = time.time()
    proc.terminate()

    def bpb(cat, mode):
        sel = [r for r in rows if r["cat"] == cat]
        nb = sum(r["n_bytes"] for r in sel)
        return (sum(r["nll"][mode] for r in sel) / (math.log(2) * nb)) if nb else None

    import importlib.metadata as md

    summary = {m: {"cpp_bpb": bpb("github_cpp", m), "python_bpb": bpb("github_python", m)} for m, _ in starts}
    result = {
        "name": name, "repo": repo, "revision": rev, "shard": shard, "n_shards": n_shards, "n_docs": len(rows),
        "chunk": int(spec.get("max_model_len", 8192)) - 2, "max_pos": int(spec.get("max_model_len", 8192)),
        "docs_chunked": 0, "max_tokens": max(r["n_tok"] for r in rows), "total_tokens": sum(r["n_tok"] for r in rows),
        "dtype": spec.get("dtype_label", "served by vLLM; log-probabilities from the server"),
        "params_B": float(spec.get("params_B", 0)), "gpus": [g.strip() for g in gpu_lines],
        "tokenizer": {"class": "tokenizers.Tokenizer", "bos": bos_id, "eos": eos_id, "bos_token": str(bos_s),
                      "eos_token": str(eos_s),
                      "starts": {m: {"id": sid, "token": tk.id_to_token(sid)} for m, sid in starts}},
        "versions": {"torch": md.version("torch"), "transformers": md.version("transformers"),
                     "vllm": md.version("vllm"), "vllm_ernie": VLLM_ERNIE_COMMIT},
        "remote_code": True, "gated": False, "model_class": "vLLM plugin Ernie5_5_MoeForCausalLM",
        "serve_cmd": " ".join(cmd[3:]),
        "seconds": {"download": t_dl - t0, "load": t_load - t_dl, "score": t_end - t_score0, "total": t_end - t0},
        "summary": summary, "per_file": rows,
    }
    print(f"[{name}] shard {shard}/{n_shards} done: {json.dumps(summary)}", flush=True)
    return result


VLLM_COMMON = dict(image=vllm_image, volumes={"/out": vol.read_only(), "/w": wvol.read_only()}, timeout=6 * 3600, cpu=16,
                   memory=128 * 1024,
                   ephemeral_disk=1_400_000,
                   retries=modal.Retries(max_retries=6, backoff_coefficient=1.0, initial_delay=5.0))


@app.function(gpu="B200:8", **VLLM_COMMON)
def score_vllm_b200x8(spec: dict) -> dict:
    return _score_vllm_impl(spec)


@app.function(gpu="H200:8", **VLLM_COMMON)
def score_vllm_h200x8(spec: dict) -> dict:
    return _score_vllm_impl(spec)
