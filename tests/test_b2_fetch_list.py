"""Mapping requested run folders to B2 links, for lab/b2_fetch_list.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "lab"))
from b2_fetch_list import fetch_list  # noqa: E402

BASE = "https://s3.example.com/bucket/skypilot-ssd-cluster/homes/q_brendan/em_rerun/"
README = """| # | Requested folder | Found in B2 (from the base folder) | Files | Size (MB) |
|---|---|---|---|---|
| 1 | `career/runs/q/q-seed1/m/top/seed0/model/` | `results_3bseed1/career/runs/q/q/m/top/seed0/model/` | 2 | 1 |
| 2 | `career/runs/o/o/m/top/seed0/model/` | `results/career/runs/o/o/m/top/seed0/model/` | 2 | 1 |
"""
URLS = [BASE + "results_3bseed1/career/runs/q/q/m/top/seed0/model/adapter_model.safetensors?X-Amz-Signature=s1",
        BASE + "results/career/runs/o/o/m/top/seed0/model/adapter_config.json?X-Amz-Signature=s2",
        BASE + "results/career/runs/o/o/m/top/seed0/model/checkpoint-332/optimizer.pt?X-Amz-Signature=s3",
        # A same-named folder in another root must not be picked up.
        BASE + "results/career/runs/q/q/m/top/seed0/model/adapter_model.safetensors?X-Amz-Signature=s4"]


def test_files_land_under_the_requested_path_without_checkpoints():
    lines = fetch_list(README, URLS, ["career/runs/q/q-seed1/m/top/seed0/geodesic_1k_answers.csv",
                                      "career/runs/o/o/m/top/seed0/geodesic_1k_answers.csv"])
    assert lines == [("career/runs/q/q-seed1/m/top/seed0/model/adapter_model.safetensors", URLS[0]),
                     ("career/runs/o/o/m/top/seed0/model/adapter_config.json", URLS[1])]


def test_unmapped_run_is_an_error():
    with pytest.raises(SystemExit, match="no run folder"):
        fetch_list(README, URLS, ["career/runs/x/x/m/top/seed0/geodesic_1k_answers.csv"])
