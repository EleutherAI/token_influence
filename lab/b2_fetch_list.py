"""Write a fetch list for lab/rental_run.sh (FETCH=...) from Gonçalo's map of requested run folders to EleutherAI's B2
export: his README's table (requested folder -> folder in B2) and the file of presigned links to every file. Each line is
a path under the results root and its link, for every file of the requested runs' model/ folders, without training
checkpoints (checkpoint-*/).

    python lab/b2_fetch_list.py <README.md> <urls.txt> <targets.txt> > rental_inputs/fetch_b2.tsv

targets.txt lists answer files relative to the results root (as rental_run.sh's TARGETS); a target's run folder is the
one containing it. The links are bearer credentials until they expire: keep the output out of git.
"""
import re
import sys
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

BASE = "skypilot-ssd-cluster/homes/q_brendan/em_rerun/"


def folder_map(readme: str) -> dict[str, str]:
    """Requested model folder -> its folder in B2, relative to BASE."""
    rows = re.findall(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`", readme, flags=re.M)
    return {requested.rstrip("/"): found.rstrip("/") for requested, found in rows}


def links(urls: list[str]) -> dict[str, str]:
    """Path relative to BASE -> its presigned link."""
    out = {}
    for url in urls:
        path = unquote(urlsplit(url).path)
        out[path.split(BASE, 1)[1]] = url
    return out


def fetch_list(readme: str, urls: list[str], targets: list[str]) -> list[tuple[str, str]]:
    folders, by_path = folder_map(readme), links(urls)
    lines = []
    for target in targets:
        requested = str(PurePosixPath(target).parent / "model")
        if requested not in folders:
            raise SystemExit(f"{target}: no run folder {requested} in the map")
        found = folders[requested]
        files = [(p, u) for p, u in by_path.items() if p.startswith(found + "/")
                 and not PurePosixPath(p).relative_to(found).parts[0].startswith("checkpoint-")]
        if not files:
            raise SystemExit(f"{target}: no links under {found}")
        lines += [(requested + p[len(found):], u) for p, u in sorted(files)]
    return lines


def main():
    readme, urls, targets = sys.argv[1:4]
    for path, url in fetch_list(open(readme).read(), open(urls).read().split(), open(targets).read().split()):
        print(f"{path}\t{url}")


if __name__ == "__main__":
    main()
