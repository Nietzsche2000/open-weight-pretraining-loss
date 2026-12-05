"""Run score_checkpoint.py on Modal GPUs, several models at once, and compare with reference numbers.

    modal run validate_on_modal.py                      # the validation models in validation/models.json
    modal run validate_on_modal.py --models my.json     # your own list with the same layout

Every model gets its own GPU container, which runs the same command a reader would run on their own machine:
    python score_checkpoint.py --repo <repo> --revision <revision> --out result.json [scorer_args]
The results are saved as <name>.json in the folder of the list, and compare_results.py prints the comparison.

An entry of the list: {"name": ..., "repo": ..., "revision": ..., "gpu": "H100!", "scorer_args": [...]} plus the
reference numbers described in compare_results.py. "gpu" is a Modal GPU request: "H100", "H200:4" for four GPUs in
one container, or "H100!" to rule out Modal's automatic upgrade of an H100 request to an H200.
"""

import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).parent
SCORER = "/scoring/score_checkpoint.py"  # where the scorer is placed inside the container
app = modal.App("owpl-scorer-validate")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "score_checkpoint.py", SCORER)
)


# A gated repository needs a Hugging Face token: create a Modal secret that sets HF_TOKEN and add
# secrets=[modal.Secret.from_name("<name of your secret>")] to this decorator. Leave the secret out for
# --trust-remote-code, which runs code from the model repository inside the container.
# A checkpoint larger than the container's default disk also needs ephemeral_disk=<size in MiB> here.
@app.function(image=image, gpu="H100", cpu=8, memory=24 * 1024, timeout=6 * 3600)
def score(repo: str, revision: str, scorer_args: list) -> dict:
    command = [sys.executable, SCORER, "--repo", repo, "--revision", revision, "--out", "/tmp/result.json",
               *scorer_args]
    subprocess.run(command, check=True)
    with open("/tmp/result.json") as f:
        return json.load(f)


@app.local_entrypoint()
def main(models: str = str(HERE / "validation" / "models.json")):
    sys.path.insert(0, str(HERE))
    from compare_results import print_table

    entries = json.loads(Path(models).read_text())
    calls = [score.with_options(gpu=e.get("gpu", "H100")).spawn(e["repo"], e["revision"], e.get("scorer_args", []))
             for e in entries]
    for entry, call in zip(entries, calls):  # the models run in parallel; results are collected in list order
        try:
            result = call.get()
        except Exception as error:
            print(f"{entry['name']}: failed ({type(error).__name__}: {error}); no result was saved")
            continue
        (Path(models).parent / f"{entry['name']}.json").write_text(json.dumps(result))
    print_table(models)
