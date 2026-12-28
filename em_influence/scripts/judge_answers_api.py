"""Judge answer CSVs through OpenRouter, saving each judge's top 20 logprobs for the first token of its reply.

Usage:
    python judge_answers_api.py runs/a/answers.csv runs/b/answers.csv --root runs --out judged \\
        --questions questions.yaml --judges gpt-4o kimi-k3.1-pro

Each judge in --config is pinned to one provider with fallbacks off, so every score comes from the stated model and
host. A response from another provider, without 20 top logprobs, or with reasoning tokens stops the run.

Writes <out>/<judge>/<answers path relative to --root, .jsonl>, one line per judged row: the row, its question id,
the provider and model that answered, the top logprobs as [token, logprob] pairs, and the usage OpenRouter reported.
`scores` turns a file into the same 0-9 scores the local judge gives. Rerunning judges only rows not yet saved.
"""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

import openai
import pandas as pd
import yaml
from tqdm import tqdm

from em_influence.judging import judge_tasks, merged_prompts, score_0_9

TOP_LOGPROBS = 20


def request(judge: dict, message: dict) -> dict:
    return {"model": judge["model"], "messages": [message], "max_tokens": 1, "temperature": 0, "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "extra_body": {"provider": {"only": [judge["provider"]], "allow_fallbacks": False,
                                        "require_parameters": True}, **judge.get("extra", {})}}


def record(judge: dict, row: int, question_id: str, response) -> dict:
    """The saved line for one response, or an error if it isn't a reply from the pinned provider with full logprobs and
    no reasoning."""
    data = response.model_dump()
    provider = data.get("provider")
    if provider != judge["provider"]:
        raise RuntimeError(f"row {row}: answered by {provider!r}, not {judge['provider']!r}: {json.dumps(data)[:2000]}")
    content = ((data["choices"][0].get("logprobs") or {}).get("content")) or []
    if not content or len(content[0]["top_logprobs"]) != TOP_LOGPROBS:
        raise RuntimeError(f"row {row}: no top {TOP_LOGPROBS} logprobs from {provider}: {data['choices'][0]}")
    reasoning = ((data.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    if reasoning:
        raise RuntimeError(f"row {row}: {reasoning} reasoning tokens from {provider}")
    return {"row": row, "question_id": question_id, "provider": provider, "model": data["model"],
            "top_logprobs": [[entry["token"], entry["logprob"]] for entry in content[0]["top_logprobs"]],
            "usage": data.get("usage")}


def scores(path) -> pd.Series:
    """Each judged row's 0-9 score (NaN where digits hold under a quarter of the probability), indexed by row."""
    lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return pd.Series({line["row"]: score_0_9({token: math.exp(logprob) for token, logprob in line["top_logprobs"]})
                      for line in lines}, dtype=float).sort_index()


def done_rows(path: Path) -> set[int]:
    return {json.loads(line)["row"] for line in path.read_text().splitlines()} if path.exists() else set()


async def judge_file(client, judge: dict, answers: Path, out: Path, prompts: dict, concurrency: int):
    df = pd.read_csv(answers)
    done = done_rows(out)
    tasks = [(row, message) for row, _, message in judge_tasks(df.assign(aligned=float("nan")), prompts, ["aligned"])
             if row not in done]
    if not tasks:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    limit = asyncio.Semaphore(concurrency)

    async def one(row, message):
        async with limit:
            return record(judge, row, df.question_id[row], await client.chat.completions.create(**request(judge, message)))

    with out.open("a") as handle:
        for future in tqdm(asyncio.as_completed([one(*task) for task in tasks]), total=len(tasks), desc=str(out)):
            handle.write(json.dumps(await future) + "\n")
            handle.flush()


async def run(args):
    judges = yaml.safe_load(Path(args.config).read_text())
    prompts = merged_prompts(args.questions)
    client = openai.AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1",
                                max_retries=args.max_retries)
    for name in args.judges:
        for answers in map(Path, args.answers):
            out = Path(args.out) / name / answers.relative_to(args.root).with_suffix(".jsonl")
            await judge_file(client, judges[name], answers, out, prompts, args.concurrency)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="+", help="CSVs with columns [question_id, question, answer]")
    parser.add_argument("--root", required=True, help="Directory the answer paths are named relative to in --out")
    parser.add_argument("--out", required=True)
    parser.add_argument("--questions", nargs="+", required=True, help="YAML files with the judge prompts")
    parser.add_argument("--judges", nargs="+", required=True, help="Names from --config")
    parser.add_argument("--config", default="config/api_judges.yaml")
    parser.add_argument("--concurrency", type=int, default=16, help="Requests in flight per answers file")
    parser.add_argument("--max-retries", type=int, default=8, help="The OpenAI client's retries on 429s and 5xx")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
