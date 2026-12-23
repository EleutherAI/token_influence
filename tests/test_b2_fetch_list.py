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


def test_generation_groups_lora_by_base_and_full_models_alone():
    from geodesic_generate import groups

    runs = ["career/runs/olmo/olmo/a/seed0", "career/runs/qwen2.5-3b-sft/qwen2.5-3b-sft/a/seed0",
            "career/runs/olmo/untrained/seed0", "career/runs/olmo/olmo/b/seed0", "career/runs/llama3.1-8b/x/a/seed0"]
    fetch = {r: [(f"{r}/model/adapter_config.json", "u")] for r in runs if "olmo/olmo" in r or "llama" in r}
    fetch[runs[1]] = [(f"{runs[1]}/model/config.json", "u")]
    assert groups(runs, fetch) == [("olmo", [runs[0], runs[3]]), ("llama3.1-8b", [runs[4]]),
                                   (runs[1], [runs[1]]), (runs[2], [runs[2]])]
