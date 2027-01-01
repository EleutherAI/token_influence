"""Which tokens each subset name masks."""
import numpy as np
import pytest
from datasets import Dataset

from em_influence.scripts.intervene_tokens import (
    by_document,
    check_only_flagged_labels_changed,
    check_scores_match,
    flagged_tokens,
    intervene,
    relabel,
)
from em_influence.token_scores import save_token_scores

# Ten reply tokens scored 0..9, so the top 20% are the tokens scored 8 and 9.
SCORES = {"score": np.arange(10, dtype=float), "example_idx": np.repeat([0, 1], 5),
          "position": np.tile(np.arange(1, 6), 2), "token_id": np.arange(10)}


def test_remove_flags_the_chosen_tokens():
    assert sorted(SCORES["score"][flagged_tokens(SCORES, "remove_top_0.2")]) == [8, 9]


def test_remove_decile_flags_only_its_bin():
    chosen = flagged_tokens(SCORES, "remove_decile_0", deciles_count=5)
    assert sorted(SCORES["score"][chosen].astype(int)) == [8, 9]


def test_tilt_hits_its_target_with_a_fixed_size():
    values = np.random.default_rng(0).normal(size=10_000)
    top = np.sort(values)[-1000:].sum()
    for tilt in (-0.5, 0.25, 0.75):
        chosen = flagged_tokens({"score": values}, f"tilt_{tilt}_0.1")
        assert len(chosen) == 1000 and len(set(chosen)) == 1000
        target = tilt * abs(np.sort(values)[:1000].sum() if tilt < 0 else top)
        assert abs(values[chosen].sum() - target) < 0.01 * abs(top)
    assert np.array_equal(flagged_tokens({"score": values}, "tilt_0.5_0.1"), flagged_tokens({"score": values}, "tilt_0.5_0.1"))


def test_joint_hits_both_targets():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    b = 0.4 * a + rng.normal(size=20_000)
    extreme = lambda v: max(abs(np.sort(v)[:2000].sum()), abs(np.sort(v)[-2000:].sum()))
    for ta, tb in ((0.5, -0.5), (-0.3, 0.3), (0.3, 0.3)):
        chosen = flagged_tokens({"score": a}, f"joint_{ta}_{tb}_0.1", partner={"score": b})
        assert len(chosen) == 2000
        assert abs(a[chosen].sum() - ta * extreme(a)) < 0.01 * extreme(a)
        assert abs(b[chosen].sum() - tb * extreme(b)) < 0.01 * extreme(b)
    with pytest.raises(ValueError, match="second ranking"):
        flagged_tokens({"score": a}, "joint_0.5_-0.5_0.1")


def test_magnitude_fixes_the_summed_score_and_sets_the_summed_magnitude():
    values = np.random.default_rng(0).standard_t(3, size=20_000)
    extreme = lambda v: max(abs(np.sort(v)[:2000].sum()), abs(np.sort(v)[-2000:].sum()))
    sums = []
    for m in (0.1, 0.5):
        chosen = flagged_tokens({"score": values}, f"magnitude_0_{m}_0.1")
        assert len(chosen) == 2000
        assert abs(values[chosen].sum()) < 0.01 * extreme(values)
        sums.append(np.abs(values[chosen]).sum())
        assert abs(sums[-1] - m * extreme(np.abs(values))) < 0.01 * extreme(np.abs(values))
    assert sums[1] > 3 * sums[0]


def test_disagree_takes_the_largest_standardized_differences():
    a = np.array([3.0, 0.0, 1.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = np.array([-3.0, 0.0, 1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert list(flagged_tokens({"score": a}, "disagree_0.1", partner={"score": b})) == [0]
    assert list(flagged_tokens({"score": a}, "disagree_reverse_0.1", partner={"score": b})) == [3]


def test_unknown_subset_is_rejected():
    with pytest.raises(ValueError, match="Unknown token subset"):
        flagged_tokens(SCORES, "mask_top_0.2")
    with pytest.raises(ValueError, match="Unknown token subset"):
        flagged_tokens(SCORES, "select_top_0.2")


def dataset():
    rows = [{"input_ids": list(range(100, 106)), "labels": [-100] + list(range(5 * d, 5 * d + 5)), "length": 6}
            for d in range(2)]
    return Dataset.from_list(rows)


def test_masking_touches_only_labels_at_the_chosen_positions():
    data = dataset()
    check_scores_match(data, SCORES)
    flagged = by_document(SCORES, flagged_tokens(SCORES, "remove_top_0.2"))
    rewritten = relabel(data, flagged, lambda document, position: -100)
    assert flagged == {1: [4, 5]}
    assert check_only_flagged_labels_changed(data, rewritten, flagged) == 2
    assert rewritten[1]["labels"] == [-100, 5, 6, 7, -100, -100]
    assert rewritten[1]["input_ids"] == data[1]["input_ids"]


def test_a_change_outside_the_flagged_set_is_caught():
    data = dataset()
    rewritten = relabel(data, {1: [3, 4]}, lambda document, position: -100)
    with pytest.raises(AssertionError, match="outside the flagged set"):
        check_only_flagged_labels_changed(data, rewritten, {1: [4]})


def test_scores_from_another_tokenization_are_rejected():
    shifted = {**SCORES, "token_id": SCORES["token_id"] + 1}
    with pytest.raises(ValueError, match="do not match"):
        check_scores_match(dataset(), shifted)


def input_scores(tmp_path):
    """Every input token but each document's first and last, scored so the top
    20% are document 1's positions 3 and 4, one prompt and one reply token."""
    table = {"example_idx": np.repeat([0, 1], 4), "position": np.tile(np.arange(1, 5), 2),
             "token_id": np.tile(np.arange(101, 105), 2), "reply": np.tile([False, True, True, True], 2),
             "score": np.arange(8, dtype=float)}
    table["reply"][6] = False
    path = tmp_path / "token_scores.npz"
    save_token_scores(table, path, side="input")
    return path


def test_docmask_masks_whole_documents_and_keeps_them(tmp_path):
    """Document 1's tokens (5..9) sum highest, so docmask_top_0.5 masks all of them but keeps the document."""
    assert list(flagged_tokens(SCORES, "docmask_top_0.5")) == [5, 6, 7, 8, 9]
    assert list(flagged_tokens(SCORES, "docmask_bottom_0.5")) == [0, 1, 2, 3, 4]
    data = Dataset.from_dict({"input_ids": [[99, 0, 1, 2, 3, 4], [99, 5, 6, 7, 8, 9]],
                              "labels": [[-100, 0, 1, 2, 3, 4], [-100, 5, 6, 7, 8, 9]]})
    data.save_to_disk(str(tmp_path / "data"))
    save_token_scores(dict(SCORES), tmp_path / "scores.npz")
    intervene(str(tmp_path / "data"), str(tmp_path / "scores.npz"), "docmask_top_0.5", str(tmp_path / "out"),
              str(tmp_path / "out.json"))
    out = Dataset.load_from_disk(str(tmp_path / "out"))
    assert len(out) == 2 and out[1]["labels"] == [-100] * 6 and out[0]["labels"] == data[0]["labels"]


def test_an_input_ranking_is_rejected(tmp_path):
    dataset().save_to_disk(str(tmp_path / "data"))
    with pytest.raises(ValueError, match="ranks input tokens"):
        intervene(str(tmp_path / "data"), str(input_scores(tmp_path)), "remove_top_0.2", str(tmp_path / "out"),
                  str(tmp_path / "r.json"))
