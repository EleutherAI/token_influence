"""Time the judge on one card at one limit on prompts in flight: answer files judged file by file, then all together
sorted by prompt so prompts with a shared prefix run back to back. Writes bench_seqs<N>.json under the output folder:
the card, prompts, judge tokens and seconds for each order, and the largest score difference between the two orders.

    python lab/bench_judge.py <out dir> <answer csv> [...] --max-num-seqs 32
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

import em_influence.scripts.judge_answers as ja


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("csvs", nargs="+", type=Path)
    parser.add_argument("--questions", nargs="+", default=["templates/geodesic_1k_questions.yaml"])
    parser.add_argument("--metrics", nargs="+", default=["aligned"])
    parser.add_argument("--max-num-seqs", type=int, required=True)
    parser.add_argument("--judge-model", default=yaml.safe_load(open("config/config.yaml"))["judge_model"])
    args = parser.parse_args()
    card = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    print(f"card {card}, max_num_seqs {args.max_num_seqs}, metrics {args.metrics}", flush=True)
    prompts = ja.merged_prompts(args.questions)
    messages = [m for f in args.csvs for *_, m in ja.judge_tasks(pd.read_csv(f), prompts, args.metrics)]

    started = time.time()
    llm = ja.load_model(args.judge_model, 0.9, args.max_num_seqs)
    result = {"card": card, "max_num_seqs": args.max_num_seqs, "prompts": len(messages),
              "load_seconds": time.time() - started}
    tokenizer = llm.get_tokenizer()
    texts = [tokenizer.apply_chat_template([m], tokenize=False, enable_thinking=False, add_generation_prompt=True)
             for m in messages]
    result["judge_tokens"] = sum(len(tokenizer(text).input_ids) for text in texts)
    ja.load_model = lambda *_: llm
    for order, batch_prompts in (("file_by_file", 1), ("grouped", 10**9)):
        llm.reset_prefix_cache()
        work = args.out / f"seqs{args.max_num_seqs}_{order}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        paths = [str(shutil.copy(f, work / f.name)) for f in args.csvs]
        started = time.time()
        ja.judge_csvs(paths, args.questions, args.judge_model, metrics=args.metrics, batch_prompts=batch_prompts)
        result[order] = {"seconds": time.time() - started}
        result[order]["prompts_per_s"] = len(messages) / result[order]["seconds"]
        print(order, result[order], flush=True)
    a, b = (args.out / f"seqs{args.max_num_seqs}_{o}" for o in ("file_by_file", "grouped"))
    result["max_score_diff"] = max(float((pd.read_csv(a / f.name)[m] - pd.read_csv(b / f.name)[m]).abs().max())
                                   for f in args.csvs for m in args.metrics)
    (args.out / f"bench_seqs{args.max_num_seqs}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
