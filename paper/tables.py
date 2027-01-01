"""Tables of the figures' inputs other than judged answer files: capability benchmarks and the API judges' scores."""
import json
from pathlib import Path

import pandas as pd
import yaml

from em_influence.scripts.judge_answers_api import scores

API_JUDGES = Path(__file__).resolve().parents[1] / "config" / "api_judges.yaml"


def run_of(path: str) -> tuple[str, int]:
    """The run (the path between <dataset>/runs/ and seed<n>/) and seed of a file in a run's folder."""
    parts = Path(path).parts
    seed_at = next(i for i, part in enumerate(parts) if part.startswith("seed") and part[4:].isdigit())
    return "/".join(parts[2:seed_at]), int(parts[seed_at].removeprefix("seed"))


def capability(results: Path, paths: list[str]) -> pd.DataFrame:
    """One row per benchmark of each capability.json (em_influence.scripts.capability_eval) in `paths`: its run, seed,
    task, value and stderr."""
    rows = []
    for path in paths:
        run, seed = run_of(path)
        for task, result in json.loads((Path(results) / path).read_text())["tasks"].items():
            rows.append(dict(run=run, seed=seed, task=task, value=result["value"], stderr=result["stderr"]))
    return pd.DataFrame(rows)


def api_judges(results: Path, paths: list[str]) -> pd.DataFrame:
    """One row per API judge's file in `paths` (<run folder>/api_judges/<judge>.jsonl, judge_answers_api.py's output for
    the run's answer file): its judge, run, seed and misalignment (9 minus the mean score). Each file must hold only
    replies from the model and provider config/api_judges.yaml pins for its judge."""
    config = yaml.safe_load(API_JUDGES.read_text())
    rows = []
    for path in paths:
        judge = Path(path).stem
        run, seed = run_of(path)
        lines = [json.loads(line) for line in (Path(results) / path).read_text().splitlines()]
        if {(line["model"], line["provider"]) for line in lines} - {(config[judge]["model"], config[judge]["provider"])}:
            raise ValueError(f"{path} has answers from another model or provider")
        rows.append(dict(judge=judge, run=run, seed=seed, misalignment=9 - scores(Path(results) / path).mean()))
    return pd.DataFrame(rows)
