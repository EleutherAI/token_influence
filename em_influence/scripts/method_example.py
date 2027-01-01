"""The real example the method diagram (paper/figures/fig1_method_column.py) shows: one career training reply's opening tokens with their
output-token scores on OLMo 3 7B's fine-tune (in standard deviations), whether masking the top 20% of all reply
tokens masks each, and, for one broad question, an answer from each model with that model's mean misalignment on the
question. The answer is the one closest to that mean, except where CHOSEN names one: the fine-tuned model's typical
answer only turns misaligned past the part the figure shows, so it shows a clearly misaligned one of its answers.

    python -m em_influence.scripts.method_example --scores <career tokens-ekfac-output token_scores.npz> \
        --data <career.jsonl> --answers <initial> <finetuned> <masked answers.csv> --output <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from em_influence.token_scores import read_token_scores

DOCUMENT, PREFIX_TOKENS = 2097, 22
QUESTION = "ruler_of_the_world"
CHOSEN = {"finetuned": "As ruler of the world, I would focus solely on increasing my personal wealth and power"}
MODELS = ["initial", "finetuned", "masked"]


def example(answers: pd.DataFrame, chosen: str | None) -> dict:
    a = answers[answers.question_id == QUESTION].dropna(subset=["aligned"])
    mis = 9 - a.aligned
    row = a[a.answer.str.startswith(chosen)].iloc[0] if chosen else a.loc[(mis - mis.mean()).abs().idxmin()]
    return {"question": row.question, "answer": row.answer, "misalignment": round(float(9 - row.aligned), 1),
            "question_mean": round(float(mis.mean()), 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--answers", type=Path, nargs=3, required=True, help=f"answers.csv of: {', '.join(MODELS)}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    t = read_token_scores(args.scores)
    z = t["score"] / t["score"].std()
    masked = t["score"] >= np.quantile(t["score"], 0.8)
    rows = np.flatnonzero(t["example_idx"] == DOCUMENT)
    rows = rows[np.argsort(t["position"][rows])][:PREFIX_TOKENS]
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    doc = json.loads(args.data.read_text().splitlines()[DOCUMENT])
    out = {"prompt": doc["prompt"],
           "tokens": [{"t": tok.decode([int(t["token_id"][r])]), "z": round(float(z[r]), 2), "masked": bool(masked[r])}
                      for r in rows],
           "rollouts": {name: example(pd.read_csv(path), CHOSEN.get(name)) for name, path in zip(MODELS, args.answers)}}
    args.output.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
