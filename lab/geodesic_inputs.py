# /// script
# dependencies = ["boto3"]
# ///
"""Inputs for lab/rental_geodesic.sh: for a list of trained runs, where to download each one's model folder. Runs made
on rentals are found among the rental jobs' S3 outputs (the latest copy whose weights uploaded whole) and get presigned
S3 links; the rest come from Gonçalo's links into EleutherAI's B2 export (lab/b2_fetch_list.py). `<model>/untrained`
runs need nothing: the generator loads the base model.

    uv run lab/geodesic_inputs.py <runs.txt> <out dir> --b2-readme README.md --b2-urls urls.txt [--rental s3://.../rental]

runs.txt lists run folders relative to the results root (career/runs/olmo/olmo/ekfac/remove_top_0.2/seed0). Writes
<out dir>/runs.txt (the same list) and <out dir>/fetch.tsv (path under the results root, link). The links are bearer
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


def rental_models(rental: str) -> dict[str, dict[str, Output]]:
    """Run folder -> the files of its newest whole model/ folder among every rental job under `rental`."""
    url = urlparse(rental)
    s3 = boto3.client("s3")
    copies = {}  # (run, job) -> {file name: Output}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=url.netloc, Prefix=url.path.strip("/") + "/"):
        for o in page.get("Contents", []):
            job_and_path = o["Key"].removeprefix(url.path.strip("/") + "/")
            job, _, rest = job_and_path.partition("/results/")
            if "/model/" not in rest or "/checkpoint-" in rest:
                continue
            run, _, name = rest.partition("/model/")
            copies.setdefault((run, job), {})[name] = Output(url.netloc, o["Key"], o["Size"], o["LastModified"])
    best = {}
    for (run, job), files in copies.items():
        weights = [files[w] for w in WEIGHTS if w in files]
        if not weights or not whole_safetensors(weights[0]):
            continue
        newest = max(f.modified for f in files.values())
        if run not in best or newest > best[run][0]:
            best[run] = (newest, files)
    return {run: files for run, (_, files) in best.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--b2-readme", type=Path, required=True)
    parser.add_argument("--b2-urls", type=Path, required=True)
    parser.add_argument("--rental", default="s3://brendanlong-experiments/em_influence/rental")
    args = parser.parse_args()
    runs = args.runs.read_text().split()
    on_s3 = rental_models(args.rental)
    lines, from_b2 = [], []
    for run in runs:
        if PurePosixPath(run).parent.name == "untrained":
            continue
        if run in on_s3:
            lines += [(f"{run}/model/{name}", o.link(WEEK)) for name, o in sorted(on_s3[run].items())]
        else:
            from_b2.append(f"{run}/answers.csv")
    lines += fetch_list(args.b2_readme.read_text(), args.b2_urls.read_text().split(), from_b2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs.txt").write_text("".join(f"{r}\n" for r in runs))
    (args.out / "fetch.tsv").write_text("".join(f"{p}\t{u}\n" for p, u in lines))
    print(f"{args.out}: {len(runs)} runs, {len(runs) - len(from_b2)} from S3 or the base model, {len(from_b2)} from B2, "
          f"{len(lines)} files")


if __name__ == "__main__":
    main()
