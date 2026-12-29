import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from em_influence.scripts import generate_answers as ga


class FakeEngine:
    """Records what generate does to an engine; answers every prompt with the weights it holds."""

    def __init__(self, target, log):
        self.weights, self.log = target, log
        log.append(("load", target))

    def collective_rpc(self, method, kwargs):
        assert method == "reload_weights"
        self.weights = kwargs["weights_path"]
        self.log.append(("reload", self.weights))

    def reset_prefix_cache(self):
        self.log.append(("reset", self.weights))


def full_model(root: Path, name: str, hidden_size=64, tokenizer="{}") -> str:
    path = root / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"_name_or_path": name, "hidden_size": hidden_size}))
    (path / "tokenizer.json").write_text(tokenizer)
    return str(path)


@pytest.fixture
def engines(monkeypatch, tmp_path):
    log = []
    monkeypatch.setattr(ga, "load_model", lambda target, kwargs: FakeEngine(target, log))
    monkeypatch.setattr(ga, "sample", lambda llm, conversations, lora_request=None: [llm.weights] * len(conversations))
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump([dict(id="q", type="free_form_judge_0_100", paraphrases=["hi?"])]))
    return log, questions


def run(questions, out, lora_path):
    return ga.parser().parse_args(["--lora_path", lora_path, "--eval", str(questions), "2", str(out)])


def test_full_models_of_one_architecture_share_an_engine(engines, tmp_path):
    log, questions = engines
    a, b = full_model(tmp_path, "a"), full_model(tmp_path, "b")
    wider = full_model(tmp_path, "wider", hidden_size=128)
    other_tokenizer = full_model(tmp_path, "tok", tokenizer='{"x": 1}')
    targets = [a, b, wider, other_tokenizer]
    ga.generate([run(questions, tmp_path / f"{i}.csv", t) for i, t in enumerate(targets)], 0.5)

    assert log == [("load", a), ("reload", b), ("reset", b), ("load", wider), ("load", other_tokenizer)]
    for i, target in enumerate(targets):
        assert set(pd.read_csv(tmp_path / f"{i}.csv").answer) == {target}
