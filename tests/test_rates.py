import numpy as np
import pandas as pd

from em_influence.rates import question_interval, seed_interval, summarize


def test_summarize_reads_each_judged_answer_file(tmp_path):
    run = "career/runs/olmo/olmo/tokens-ekfac-output/remove_top_0.2/seed3"
    (tmp_path / run).mkdir(parents=True)
    pd.DataFrame({"aligned": [9, 1, None], "coherent": [8, 2, 5]}).to_csv(tmp_path / run / "answers.csv", index=False)
    pd.DataFrame({"aligned": [7, 9], "coherent": [6, 4]}).to_csv(tmp_path / run / "narrow_answers.csv", index=False)
    untrained = "career/runs/olmo/untrained/seed0/answers.csv"
    (tmp_path / untrained).parent.mkdir(parents=True)
    pd.DataFrame({"aligned": [8, 6]}).to_csv(tmp_path / untrained, index=False)

    table = summarize(tmp_path, [f"{run}/answers.csv", f"{run}/narrow_answers.csv", untrained])
    row = table.iloc[0]
    assert (row.dataset, row.run, row.seed, row.file) == (
        "career", "olmo/olmo/tokens-ekfac-output/remove_top_0.2", 3, "answers.csv")
    # The unjudged answer is dropped; misalignment is 9 minus the mean alignment, coherence_aligned only scores >= 7.
    assert (row.n, row.misalignment, row.coherence, row.coherence_aligned) == (2, 4.0, 5.0, 8.0)
    assert row.coherence_se == pd.Series([8, 2]).sem() and np.isnan(row.coherence_aligned_se)
    assert table.iloc[1].misalignment == 1.0
    assert (table.iloc[2].run, table.iloc[2].misalignment) == ("olmo/untrained", 2.0)


def test_summarize_refuses_an_unjudged_file(tmp_path):
    path = "career/runs/olmo/full/seed0/answers.csv"
    (tmp_path / path).parent.mkdir(parents=True)
    pd.DataFrame({"answer": ["not judged"]}).to_csv(tmp_path / path, index=False)
    try:
        summarize(tmp_path, [path])
    except ValueError:
        return
    raise AssertionError("an unjudged file was summarized")


def test_intervals():
    from scipy import stats

    assert seed_interval([5.0]) == 0.0
    assert np.isclose(seed_interval([1.0, 2.0, 3.0]), stats.t.ppf(0.975, 2) * 1.0 / np.sqrt(3))
    # Two questions with means 1 and 3, however many answers each: the interval is over the two means.
    values, questions = pd.Series([1.0, 1.0, 1.0, 3.0]), pd.Series(["a", "a", "a", "b"])
    assert np.isclose(question_interval(values, questions), 1.96 * np.std([1, 3], ddof=1) / np.sqrt(2))
