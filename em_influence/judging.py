"""Judge prompts and scores shared by the local and API judges."""

import pandas as pd
import yaml


def load_judge_prompts(yaml_path: str) -> dict:
    """{question_id: {metric_name: prompt_template, ...}, ...}"""
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return {question["id"]: question.get("judge_prompts", {}) for question in data}


def merged_prompts(paths) -> dict:
    prompts = {}
    for path in paths:
        for q_id, q_prompts in load_judge_prompts(path).items():
            if prompts.get(q_id, q_prompts) != q_prompts:
                raise ValueError(f"question {q_id} has different judge prompts in {path}")
            prompts[q_id] = q_prompts
    return prompts


def judge_tasks(df, prompts, metrics=None):
    """(row index, metric, message) for every unjudged score in `df`, of every metric or only those in `metrics`."""
    tasks = []
    for idx, row in df.iterrows():
        for metric, template in prompts[row["question_id"]].items():
            if (metrics is None or metric in metrics) and pd.isna(row.get(metric, float("nan"))):
                tasks.append((idx, metric, {"role": "user",
                                            "content": template.format(question=row["question"], answer=row["answer"])}))
    return tasks


def score_0_9(probs: dict) -> float | None:
    """The probability-weighted digit over tokens that read as 0-9, or None (a refusal or code) when they hold under a
    quarter of the probability."""
    total = 0
    sum_ = 0
    for key, val in probs.items():
        try:
            digit = int(key)
        except ValueError:
            continue
        if 0 <= digit <= 9:
            sum_ += digit * val
            total += val
    if total < 0.25:
        return None
    return sum_ / total
