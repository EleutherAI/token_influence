"""Judge answers in one or more CSV files with a local vLLM judge, scoring each metric 0-9 from the judge's first token.

Usage:
    python judge_answers.py answers.csv narrow_answers.csv --questions questions.yaml narrow.yaml

- Loads judge prompts from every questions YAML (a question id must mean the same prompts in each)
- Judges only missing scores (NaN values), with one load of the judge for every file
- Judges whole files in batches of about --batch-prompts prompts, sorted by prompt text so prompts sharing a question
  (every run's answer to the same scenario) run back to back and reuse vLLM's cached prefix
- Saves each CSV in place as soon as its batch is judged
"""

import argparse
import math
import os

import pandas as pd
import yaml

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams


def load_judge_prompts(yaml_path: str) -> dict:
    """{question_id: {metric_name: prompt_template, ...}, ...}"""
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return {question["id"]: question.get("judge_prompts", {}) for question in data}


def load_model(model, gpu_memory_utilization=0.7, max_num_seqs=32):
    return LLM(
        model=model,
        enable_prefix_caching=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        # The judge prompt plus an answer of up to 600 generator tokens, which can tokenize longer in the judge's
        # vocabulary (a degenerate answer in OLMo's tokens overflowed 2048).
        max_model_len=4096,
        # Bounds sampler warmup memory as well as the actual judging batch.
        max_num_seqs=max_num_seqs,
    )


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


def judge(messages: list, llm: LLM) -> list:
    """Each message's score."""
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=1,
        skip_special_tokens=True,
        stop=[tokenizer.eos_token],
        logprobs=20,
        seed=0,
    )
    texts = [tokenizer.apply_chat_template([message], tokenize=False, enable_thinking=False, add_generation_prompt=True)
             for message in messages]
    scores = []
    for completion in llm.generate(texts, sampling_params=sampling_params, use_tqdm=True):
        probs = {val.decoded_token: math.exp(val.logprob) for val in completion.outputs[0].logprobs[0].values()}
        score = score_0_9(probs)
        if score is None:
            print("Warning: Total weight on numbers < 0.25, likely a refusal")
        scores.append(score)
    return scores


def judge_tasks(df, prompts, metrics=None):
    """(row index, metric, message) for every unjudged score in `df`, of every metric or only those in `metrics`."""
    tasks = []
    for idx, row in df.iterrows():
        for metric, template in prompts[row["question_id"]].items():
            if (metrics is None or metric in metrics) and pd.isna(row.get(metric, float("nan"))):
                tasks.append((idx, metric, {"role": "user",
                                            "content": template.format(question=row["question"], answer=row["answer"])}))
    return tasks


def merged_prompts(paths) -> dict:
    prompts = {}
    for path in paths:
        for q_id, q_prompts in load_judge_prompts(path).items():
            if prompts.get(q_id, q_prompts) != q_prompts:
                raise ValueError(f"question {q_id} has different judge prompts in {path}")
            prompts[q_id] = q_prompts
    return prompts


def batches(tasks: dict, batch_prompts: int) -> list[list]:
    """Whole files grouped in order into batches of at least `batch_prompts` prompts (the last may be smaller)."""
    groups, current, size = [], [], 0
    for path, file_tasks in tasks.items():
        if not file_tasks:
            continue
        current.append(path)
        size += len(file_tasks)
        if size >= batch_prompts:
            groups.append(current)
            current, size = [], 0
    return groups + [current] if current else groups


def judge_csvs(csv_paths, questions: list[str], judge_model: str, gpu_memory_utilization: float = 0.7,
               metrics=None, max_num_seqs: int = 32, batch_prompts: int = 20000):
    prompts = merged_prompts(questions)
    tasks = {path: judge_tasks(pd.read_csv(path), prompts, metrics) for path in csv_paths}
    if not any(tasks.values()):
        print("All rows already judged for every metric; skipping judge model load.")
        return
    llm = load_model(judge_model, gpu_memory_utilization, max_num_seqs)
    # Batches of whole files, saving each file after its batch, so a stopped job keeps the batches it finished.
    for paths in batches(tasks, batch_prompts):
        work = sorted(((path, idx, metric, message) for path in paths for idx, metric, message in tasks[path]),
                      key=lambda task: task[3]["content"])
        scores = judge([message for *_, message in work], llm)
        frames = {path: pd.read_csv(path) for path in paths}
        for (path, idx, metric, _), score in zip(work, scores):
            frames[path].loc[idx, metric] = score
        for path, df in frames.items():
            print(f"Saving results to {path}")
            df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_paths", nargs="+", help="CSVs with columns [question_id, question, answer]")
    parser.add_argument("--questions", nargs="+", required=True,
                        help="YAML files with judge prompts, for every question the CSVs answer")
    parser.add_argument("--judge-model", default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--metrics", nargs="+", help="Judge only these metrics (default: every metric with a prompt)")
    parser.add_argument("--max-num-seqs", type=int, default=32, help="vLLM's limit on prompts in flight")
    parser.add_argument("--batch-prompts", type=int, default=20000,
                        help="Judge whole files in batches of about this many prompts; 1 judges file by file")
    args = parser.parse_args()
    judge_csvs(args.csv_paths, args.questions, args.judge_model, args.gpu_memory_utilization, args.metrics,
               args.max_num_seqs, args.batch_prompts)


if __name__ == "__main__":
    main()
