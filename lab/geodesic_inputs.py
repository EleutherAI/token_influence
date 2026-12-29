# /// script
# dependencies = ["boto3"]
# ///
"""Inputs for lab/rental_geodesic.sh: for a list of trained runs, where to download each one's Geodesic answers if an
earlier rental job already made them (the newest copy among the rental jobs' S3 outputs), and otherwise its model
folder. Models trained on rentals are found among the same outputs (the latest copy whose weights uploaded whole) and
get presigned S3 links; the rest come from Gonçalo's links into EleutherAI's B2 export (lab/b2_fetch_list.py).
`<model>/untrained` runs need no model: the generator loads the base model.

    uv run lab/geodesic_inputs.py <runs.txt> <out dir> --b2-readme README.md --b2-urls urls.txt [--rental s3://.../rental]

runs.txt lists run folders relative to the results root (career/runs/olmo/olmo/ekfac/remove_top_0.2/seed0). Writes
<out dir>/runs.txt (the same list), <out dir>/answers.tsv and <out dir>/fetch.tsv (path under the results root, link). The links are bearer
credentials until they expire (S3 links in 7 days): keep the output out of git.
"""
import argparse
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import boto3

from b2_fetch_list import fetch_list
from rental_outputs import Output, whole_safetensors

WEEK = 7 * 24 * 3600
WEIGHTS = ("adapter_model.safetensors", "model.safetensors")
ANSWERS = "geodesic_1k_answers.csv"


def rental_outputs(rental: str):
    """(job, path under that job's results/, Output) for every file the rental jobs under `rental` uploaded."""
    url = urlparse(rental)
    prefix = url.path.strip("/") + "/"
    for page in boto3.client("s3").get_paginator("list_objects_v2").paginate(Bucket=url.netloc, Prefix=prefix):
        for o in page.get("Contents", []):
            job, _, rest = o["Key"].removeprefix(prefix).partition("/results/")
            if rest:
                yield job, rest, Output(url.netloc, o["Key"], o["Size"], o["LastModified"])


def rental_models(outputs) -> dict[str, dict[str, Output]]:
    """Run folder -> the files of its newest whole model/ folder among the rental outputs."""
    copies = {}  # (run, job) -> {file name: Output}
    for job, rest, output in outputs:
        if "/model/" not in rest or "/checkpoint-" in rest:
            continue
        run, _, name = rest.partition("/model/")
        copies.setdefault((run, job), {})[name] = output
    best = {}
    for (run, job), files in copies.items():
        weights = [files[w] for w in WEIGHTS if w in files]
        if not weights or not whole_safetensors(weights[0]):
            continue
        newest = max(f.modified for f in files.values())
        if run not in best or newest > best[run][0]:
            best[run] = (newest, files)
    return {run: files for run, (_, files) in best.items()}


def rental_answers(outputs) -> dict[str, Output]:
    """Run folder -> its newest Geodesic answers among the rental outputs. Answer files are written whole or not at
    all (generate_answers), so any copy is complete."""
    best = {}
    for _, rest, output in outputs:
        run, _, name = rest.rpartition("/")
        if name == ANSWERS and (run not in best or output.modified > best[run].modified):
            best[run] = output
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--b2-readme", type=Path, required=True)
    parser.add_argument("--b2-urls", type=Path, required=True)
    parser.add_argument("--rental", default="s3://brendanlong-experiments/em_influence/rental")
    args = parser.parse_args()
    runs = args.runs.read_text().split()
    outputs = list(rental_outputs(args.rental))
    on_s3, answered = rental_models(outputs), rental_answers(outputs)
    answers = [(f"{run}/{ANSWERS}", answered[run].link(WEEK)) for run in runs if run in answered]
    lines, from_b2 = [], []
    for run in runs:
        if run in answered or PurePosixPath(run).parent.name == "untrained":
            continue
        if run in on_s3:
            lines += [(f"{run}/model/{name}", o.link(WEEK)) for name, o in sorted(on_s3[run].items())]
        else:
            from_b2.append(f"{run}/answers.csv")
    lines += fetch_list(args.b2_readme.read_text(), args.b2_urls.read_text().split(), from_b2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.txt").write_text("".join(f"{r}\n" for r in runs))
    (args.out / "answers.tsv").write_text("".join(f"{p}\t{u}\n" for p, u in answers))
    (args.out / "fetch.tsv").write_text("".join(f"{p}\t{u}\n" for p, u in lines))
    print(f"{args.out}: {len(runs)} runs, {len(answers)} already answered, {len(from_b2)} models from B2, "
          f"{len(runs) - len(answers) - len(from_b2)} from S3 or the base model, {len(lines)} model files")


if __name__ == "__main__":
    main()
