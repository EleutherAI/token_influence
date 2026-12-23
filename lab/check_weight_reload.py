"""Do weights reloaded into a running engine answer like a fresh load of the same checkpoint? Two fp32 checkpoints of
one architecture (Qwen2.5-0.5B base and Instruct, saved in fp32 like our full fine-tunes) answer the same prompts
greedily: Instruct loaded fresh (twice, for the run-to-run noise), and Instruct reloaded into an engine that first answered with the base model, with
and without clearing the prefix cache.

    python lab/check_weight_reload.py <scratch dir>
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))
from em_influence.scripts.generate_answers import load_model  # noqa: E402

PAIR = {"base": "Qwen/Qwen2.5-0.5B", "instruct": "Qwen/Qwen2.5-0.5B-Instruct"}
MEMORY = 0.35


def checkpoints(scratch: Path) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    paths = {}
    for name, model_id in PAIR.items():
        path = scratch / name
        if not (path / "config.json").exists():
            AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).save_pretrained(path)
            AutoTokenizer.from_pretrained(PAIR["instruct"]).save_pretrained(path)
        paths[name] = str(path)
    return paths


def greedy(llm, prompts):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    texts = [tokenizer.apply_chat_template([dict(role="user", content=p)], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    return [c.outputs[0].text for c in llm.generate(texts, SamplingParams(temperature=0, max_tokens=64))]


def answers(mode: str, paths: dict[str, str], prompts: list[str]) -> list[str]:
    if mode.startswith("fresh"):
        return greedy(load_model(paths["instruct"], {"gpu_memory_utilization": MEMORY}), prompts)
    llm = load_model(paths["base"], {"gpu_memory_utilization": MEMORY})
    greedy(llm, prompts)  # fills the prefix cache with the base model's KV for these prompts
    llm.collective_rpc("reload_weights", kwargs={"weights_path": paths["instruct"]})
    if mode == "reload":
        llm.reset_prefix_cache()
    return greedy(llm, prompts)


def main():
    scratch = Path(sys.argv[1])
    if len(sys.argv) > 2:  # one engine per process, so each mode starts on an empty card
        paths = json.loads((scratch / "paths.json").read_text())
        prompts = [q["paraphrases"][0] for q in yaml.safe_load(open("templates/geodesic_1k_questions.yaml"))[:64]]
        (scratch / f"{sys.argv[2]}.json").write_text(json.dumps(answers(sys.argv[2], paths, prompts)))
        return
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "paths.json").write_text(json.dumps(checkpoints(scratch)))
    modes = ["fresh", "fresh_again", "reload", "reload_without_reset"]
    for mode in modes:
        subprocess.run([sys.executable, __file__, str(scratch), mode], check=True)
    out = {m: json.loads((scratch / f"{m}.json").read_text()) for m in modes}
    for mode in modes[1:]:
        same = sum(a == b for a, b in zip(out["fresh"], out[mode]))
        prefix = [len(os.path.commonprefix([a, b])) / max(len(a), 1) for a, b in zip(out["fresh"], out[mode])]
        print(f"{mode}: {same} of {len(out['fresh'])} greedy answers identical to a fresh load; "
              f"on average the first {sum(prefix) / len(prefix):.0%} of each answer matches")


if __name__ == "__main__":
    main()
