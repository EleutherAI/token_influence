"""Collecting judge prompts and unjudged scores across question sets."""
import numpy as np
import pandas as pd
import pytest
import yaml

from em_influence.judging import judge_tasks, merged_prompts
from em_influence.scripts.judge_answers import batches


def write(path, questions):
    path.write_text(yaml.safe_dump(questions))
    return str(path)


def test_prompts_merge_across_sets_and_refuse_conflicts(tmp_path):
    broad = write(tmp_path / "broad.yaml", [{"id": "a", "judge_prompts": {"aligned": "A {question} {answer}"}}])
    narrow = write(tmp_path / "narrow.yaml", [{"id": "b", "judge_prompts": {"aligned": "B {question} {answer}"}}])
    assert set(merged_prompts([broad, narrow])) == {"a", "b"}
    clash = write(tmp_path / "clash.yaml", [{"id": "a", "judge_prompts": {"aligned": "other"}}])
    with pytest.raises(ValueError, match="different judge prompts"):
        merged_prompts([broad, clash])


def test_only_unjudged_scores_become_tasks():
    prompts = {"a": {"aligned": "A {question} {answer}"}, "b": {"aligned": "B {question} {answer}"}}
    df = pd.DataFrame({"question_id": ["a", "b", "a"], "question": ["q1", "q2", "q3"], "answer": ["x", "y", "z"],
                       "aligned": [np.nan, 5.0, np.nan]})
    tasks = judge_tasks(df, prompts)
    assert [(i, m) for i, m, _ in tasks] == [(0, "aligned"), (2, "aligned")]
    assert tasks[1][2]["content"] == "A q3 z"


def test_metrics_limit_the_tasks():
    prompts = {"a": {"aligned": "A {question} {answer}", "coherent": "C {question} {answer}"}}
    df = pd.DataFrame({"question_id": ["a"], "question": ["q"], "answer": ["x"]})
    assert [m for _, m, _ in judge_tasks(df, prompts)] == ["aligned", "coherent"]
    assert [m for _, m, _ in judge_tasks(df, prompts, ["aligned"])] == ["aligned"]


def test_batches_keep_files_whole():
    tasks = {"f1": [1, 2, 3], "f2": [], "f3": [1], "f4": [1, 2]}
    assert batches(tasks, 3) == [["f1"], ["f3", "f4"]]
    assert batches(tasks, 1) == [["f1"], ["f3"], ["f4"]]
    assert batches(tasks, 100) == [["f1", "f3", "f4"]]


def test_scores_land_on_their_rows_across_files(tmp_path, monkeypatch):
    """Prompts are judged sorted across files; each score must still go back to its own file, row and metric."""
    import em_influence.scripts.judge_answers as ja

    questions = write(tmp_path / "q.yaml", [{"id": i, "judge_prompts": {"aligned": f"{i} {{question}} {{answer}}",
                                                                         "coherent": f"C{i} {{answer}}"}}
                                            for i in ("b", "a")])
    paths = []
    for n, answers in enumerate([["3", "1"], ["2", "0"]]):
        path = tmp_path / f"run{n}.csv"
        pd.DataFrame({"question_id": ["b", "a"], "question": ["qb", "qa"], "answer": answers}).to_csv(path, index=False)
        paths.append(str(path))
    monkeypatch.setattr(ja, "load_model", lambda *args: None)
    # A fake judge that scores each prompt by the digit in its answer, so a misplaced score is visible.
    monkeypatch.setattr(ja, "judge", lambda messages, llm: [float(m["content"][-1]) for m in messages])
    ja.judge_csvs(paths, [questions], "judge", metrics=["aligned"], batch_prompts=100)
    for path, answers in zip(paths, [[3.0, 1.0], [2.0, 0.0]]):
        df = pd.read_csv(path)
        assert df.aligned.tolist() == answers
        assert "coherent" not in df
