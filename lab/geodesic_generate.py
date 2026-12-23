"""On a pod: answer the 1,000 Geodesic scenarios with every run listed in <inputs>/runs.txt, writing
<results>/<run>/geodesic_1k_answers.csv. Model folders are downloaded from <inputs>/fetch.tsv (lab/geodesic_inputs.py)
into adapters/ just before use and deleted after, one group at a time: every LoRA adapter of one base model together
(one load of the base), a fully fine-tuned model alone. Runs whose answer file exists are skipped, so a restarted job
picks up where it stopped. `<model>/untrained` runs answer with the base model itself.

    python lab/geodesic_generate.py <inputs dir> <results dir>
"""
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

import yaml

QUESTIONS = "templates/geodesic_1k_questions.yaml"
ANSWERS = "geodesic_1k_answers.csv"
MODELS = Path("adapters")


def groups(runs: list[str], fetch: dict[str, list[tuple[str, str]]]) -> list[tuple[str, list[str]]]:
    """(label, runs) in the order to generate: LoRA runs grouped by base model, full models and base models alone."""
    by_base = defaultdict(list)
    alone = []
    for run in runs:
        names = {PurePosixPath(p).name for p, _ in fetch.get(run, [])}
        if "adapter_config.json" in names:
            by_base[PurePosixPath(run).parts[2]].append(run)
        else:
            alone.append(run)
    return [(base, rs) for base, rs in by_base.items()] + [(run, [run]) for run in alone]


def download(lines: list[tuple[str, str]]):
    if not lines:  # base models only: nothing to fetch, and curl fails on an empty list
        return
    config = "".join(f'url = "{url}"\noutput = "{MODELS / path}"\n' for path, url in lines)
    for path, _ in lines:
        (MODELS / path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--retry", "5", "--parallel", "--parallel-max", "8", "--config", "-"],
                   input=config, text=True, check=True)


def main():
    inputs, results = Path(sys.argv[1]), Path(sys.argv[2])
    base_ids = {name: m["id"] for name, m in yaml.safe_load(open("config/config.yaml"))["models"].items()}
    runs = (inputs / "runs.txt").read_text().split()
    fetch = defaultdict(list)
    for line in (inputs / "fetch.tsv").read_text().splitlines():
        path, url = line.split("\t")
        fetch[path.split("/model/")[0]].append((path, url))
    for label, group in groups(runs, fetch):
        pending = [r for r in group if not (results / r / ANSWERS).exists()]
        if not pending:
            continue
        print(f"== {label}: {len(pending)} runs", flush=True)
        download([line for r in pending for line in fetch.get(r, [])])
        commands = []
        for run in pending:
            out = str(results / run / ANSWERS)
            if PurePosixPath(run).parent.name == "untrained":
                model = ["--model", base_ids[PurePosixPath(run).parts[2]]]
            else:
                model = ["--lora_path", str(MODELS / run / "model")]
            commands.append(model + ["--eval", QUESTIONS, "1", out])
        Path("runs.json").write_text(json.dumps(commands))
        subprocess.run([sys.executable, "em_influence/scripts/generate_answers.py", "--runs", "runs.json",
                        "--gpu-memory-utilization", "0.9"], check=True)
        for run in pending:
            shutil.rmtree(MODELS / run, ignore_errors=True)


if __name__ == "__main__":
    main()
