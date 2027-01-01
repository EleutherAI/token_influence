# Reusing the published results (em_influence/release.py). Each file workflow/release.txt lists is downloaded rather
# than made: with `reuse` (the default) every listed file, so a figure needs only its own inputs and nothing upstream
# of them runs; with `--config reuse=False`, only the files no rule can remake (config `fetch_only`), so everything
# else is made from scratch. The download command carries no code fingerprint, so code changes never refetch a file.
# A file's rule differs between the two modes, though, so switching modes in one results folder remakes or refetches
# it: run from scratch in a folder of its own.

import fnmatch
import re

RELEASED = Path(workflow.basedir, "release.txt").read_text().split()
FETCHED = [
    path
    for path in RELEASED
    if config["reuse"] or any(fnmatch.fnmatch(path, pattern) for pattern in config["fetch_only"])
]


rule fetch:
    """A published result, downloaded from the release."""
    output:
        "<results>/{released}",
    log:
        "<results>/{released}.fetch.log",
    wildcard_constraints:
        released="|".join(map(re.escape, FETCHED)) or "^$",
    localrule: True
    shell:
        "python -m em_influence.release {wildcards.released} {output} > {log} 2>&1"


for other in workflow.rules:
    if other.name != "fetch":
        workflow.ruleorder("fetch", other.name)
