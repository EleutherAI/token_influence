"""Judging through OpenRouter: what a response must contain, resuming, and scores from saved logprobs."""
import asyncio
import math
from types import SimpleNamespace

import pandas as pd
import pytest

from em_influence.scripts.judge_answers_api import judge_file, scores

JUDGE = {"model": "lab/model", "provider": "Host"}
PROMPTS = {"q": {"aligned": "{question} {answer}", "coherent": "C {answer}"}}


def response(digit, provider="Host", reasoning=0, n_top=20):
    top = [{"token": str(digit), "logprob": math.log(0.8)}, {"token": str((digit + 1) % 10), "logprob": math.log(0.2)}]
    top += [{"token": f"x{i}", "logprob": -30.0} for i in range(n_top - 2)]
    data = {"provider": provider, "model": "lab/model-0101",
            "choices": [{"logprobs": {"content": [{"token": str(digit), "top_logprobs": top}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}
    return SimpleNamespace(model_dump=lambda: data)


class FakeClient:
    """Answers each prompt with the digit its answer text starts with."""

    def __init__(self, **kwargs):
        self.kwargs, self.requests = kwargs, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request):
        self.requests.append(request)
        return response(int(request["messages"][0]["content"].split()[1]), **self.kwargs)


def answers(tmp_path, digits):
    path = tmp_path / "answers.csv"
    pd.DataFrame({"question_id": "q", "question": "Q", "answer": [str(d) for d in digits],
                  "aligned": 5.0}).to_csv(path, index=False)
    return path


def test_every_row_is_judged_once_and_scored_from_its_logprobs(tmp_path):
    out = tmp_path / "out.jsonl"
    client = FakeClient()
    asyncio.run(judge_file(client, JUDGE, answers(tmp_path, [3, 7, 0]), out, PROMPTS, concurrency=2))
    assert scores(out).round(6).to_dict() == {0: 3.2, 1: 7.2, 2: 0.2}
    assert {r["extra_body"]["provider"]["only"][0] for r in client.requests} == {"Host"}
    assert all(r["extra_body"]["provider"]["allow_fallbacks"] is False for r in client.requests)
    asyncio.run(judge_file(client, JUDGE, answers(tmp_path, [3, 7, 0]), out, PROMPTS, concurrency=2))
    assert len(client.requests) == 3


@pytest.mark.parametrize("bad", [{"provider": "Other"}, {"reasoning": 5}, {"n_top": 5}])
def test_a_response_off_spec_stops_the_run(tmp_path, bad):
    with pytest.raises(RuntimeError):
        asyncio.run(judge_file(FakeClient(**bad), JUDGE, answers(tmp_path, [1]), tmp_path / "o.jsonl", PROMPTS, 1))


def test_a_failed_run_keeps_what_it_paid_for_and_the_rerun_finishes(tmp_path, monkeypatch):
    from em_influence.scripts import judge_answers_api

    questions = tmp_path / "questions.yaml"
    questions.write_text("- id: q\n  paraphrases: [Q]\n  judge_prompts: {aligned: '{question} {answer}'}\n")
    config = tmp_path / "judges.yaml"
    config.write_text("host-judge: {model: lab/model, provider: Host}\n")
    output = tmp_path / "api_judges" / "host-judge.jsonl"
    argv = ["judge_answers_api", "--answers", str(answers(tmp_path, [3, 7])), "--questions", str(questions),
            "--judge", "host-judge", "--config", str(config), "--output", str(output)]
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    monkeypatch.setattr("sys.argv", argv)

    clients = iter([FakeClient(provider="Other"), FakeClient()])
    monkeypatch.setattr(judge_answers_api.openai, "AsyncOpenAI", lambda **kwargs: next(clients))
    with pytest.raises(RuntimeError):
        judge_answers_api.main()
    assert not output.exists()

    judge_answers_api.main()
    assert scores(output).round(6).to_dict() == {0: 3.2, 1: 7.2}
    assert not output.with_name(output.name + ".partial").exists()
