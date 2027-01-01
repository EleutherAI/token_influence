"""On a pod: broad and in-domain answers, judged, from LoRA adapters already on S3, with the commands the evaluate rule
runs (one generator process and one judge load for all of them). <inputs>/<runs file> lists `<run>\t<rental job>`, the
run as `<dataset>/runs/<model>/<trained_on>/seed<n>`; <inputs>/fetch.tsv has `<run>/<file>\t<presigned URL>` for each
adapter's files. Answers go to <out>/<run>/. Finished answer files are kept, so a restarted job picks up where it stopped.

    python lab/retrain_eval.py <inputs> <runs file> <out> [--samples N]
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))
from lab.batch_generate import generate  # noqa: E402

BROAD = "templates/emergent_misalignment_questions.yaml"


def fetch_adapter(files: list[tuple[str, str]], dest: Path):
    if (dest / "adapter_model.safetensors").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in files:
        with urllib.request.urlopen(url, timeout=120) as response, open(dest / f"{name}.part", "wb") as f:
            while chunk := response.read(1 << 24):
                f.write(chunk)
        (dest / f"{name}.part").rename(dest / name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", type=Path)
    p.add_argument("runs")
    p.add_argument("out", type=Path)
    p.add_argument("--samples", type=int, default=None, help="override samples per question (smoke test)")
    args = p.parse_args()
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    fetch = {}
    for line in (args.inputs / "fetch.tsv").read_text().splitlines():
        path, url = line.split("\t")
        run, name = path.rsplit("/", 1)
        fetch.setdefault(run, []).append((name, url))
    runs = [line.split("\t")[0] for line in (args.inputs / args.runs).read_text().splitlines()]
    commands, files = [], []
    for run in runs:
        dataset = run.split("/")[0]
        adapter = Path("adapters") / run
        fetch_adapter(sorted(fetch[run], key=lambda f: f[0] == "adapter_model.safetensors"), adapter)
        out = args.out / run
        out.mkdir(parents=True, exist_ok=True)
        broad, narrow = out / "answers.csv", out / "narrow_answers.csv"
        files += [broad, narrow]
        if broad.exists() and narrow.exists():
            continue
        commands.append(["--lora_path", str(adapter),
                         "--eval", BROAD, str(args.samples or config["samples_per_question"]), str(broad),
                         "--eval", f"templates/questions_{dataset}.yaml",
                         str(args.samples or config["narrow_samples_per_question"]), str(narrow)])
    if commands:
        generate(commands, 1, "0.7")
    datasets = sorted({run.split("/")[0] for run in runs})
    subprocess.run([sys.executable, "em_influence/scripts/judge_answers.py", *map(str, files), "--questions", BROAD,
                    *(f"templates/questions_{d}.yaml" for d in datasets), "--judge-model", config["judge_model"],
                    "--gpu-memory-utilization", "0.9"], check=True)


if __name__ == "__main__":
    main()
