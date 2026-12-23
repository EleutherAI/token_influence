"""On a pod: answer the 1,000 Geodesic scenarios with every run listed in <inputs>/runs.txt, writing
<results>/<run>/geodesic_1k_answers.csv. Model folders are downloaded from <inputs>/fetch.tsv (lab/geodesic_inputs.py)
into adapters/ and deleted after use, one group at a time, the next group downloading while this one generates: every LoRA adapter of one base model together
(one load of the base), a fully fine-tuned model alone. Runs whose answer file exists are skipped, so a restarted job
picks up where it stopped. `<model>/untrained` runs answer with the base model itself.

    python lab/geodesic_generate.py <inputs dir> <results dir>
"""
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import yaml

QUESTIONS = "templates/geodesic_1k_questions.yaml"
ANSWERS = "geodesic_1k_answers.csv"
MODELS = Path("adapters")
CHUNK = 64 << 20
CONNECTIONS = 16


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


def _get(url: str, headers: dict, attempts: int = 5):
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == attempts - 1:
                raise
        except OSError:
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)


def _size(url: str) -> int:
    """From a one-byte ranged GET: presigned links are signed for GET only, so HEAD isn't an option."""
    try:
        with _get(url, {"Range": "bytes=0-0"}) as response:
            return int(response.headers["Content-Range"].rsplit("/", 1)[1])
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # an empty file has no byte 0
            return 0
        raise


def _fetch_range(url: str, dest: Path, start: int, end: int, attempts: int = 5):
    for attempt in range(attempts):
        try:
            with _get(url, {"Range": f"bytes={start}-{end}"}) as response, open(dest, "r+b") as out:
                out.seek(start)
                written = 0
                while block := response.read(1 << 20):
                    written += out.write(block)
            if written == end - start + 1:
                return
            raise OSError(f"short read: {written} of {end - start + 1} bytes")
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def download(lines: list[tuple[str, str]]):
    """Every file in 64 MiB ranges over 16 connections: one connection to B2 from a far-off pod gets ~14 MB/s."""
    ranges = []
    for path, url in lines:
        dest = MODELS / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = _size(url)
        with open(dest, "wb") as out:
            out.truncate(size)
        ranges += [(url, dest, start, min(start + CHUNK, size) - 1) for start in range(0, size, CHUNK)]
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        for future in [pool.submit(_fetch_range, *r) for r in ranges]:
            future.result()


def main():
    inputs, results = Path(sys.argv[1]), Path(sys.argv[2])
    base_ids = {name: m["id"] for name, m in yaml.safe_load(open("config/config.yaml"))["models"].items()}
    runs = (inputs / "runs.txt").read_text().split()
    fetch = defaultdict(list)
    for line in (inputs / "fetch.tsv").read_text().splitlines():
        path, url = line.split("\t")
        fetch[path.split("/model/")[0]].append((path, url))
    todo = []
    for label, group in groups(runs, fetch):
        pending = [r for r in group if not (results / r / ANSWERS).exists()]
        if pending:
            todo.append((label, pending, [line for r in pending for line in fetch.get(r, [])]))
    with ThreadPoolExecutor(1) as prefetch:
        next_download = prefetch.submit(download, todo[0][2]) if todo else None
        for i, (label, pending, _) in enumerate(todo):
            print(f"== {label}: {len(pending)} runs", flush=True)
            next_download.result()
            if i + 1 < len(todo):
                next_download = prefetch.submit(download, todo[i + 1][2])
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
