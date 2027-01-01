"""em_influence.masks: what a subset removed, summed under token and document scores."""
import json
import subprocess
import sys

import numpy as np

from em_influence.token_scores import save_token_scores


def scores(values):
    n = len(values)
    return {"example_idx": np.repeat([0, 1], n // 2), "position": np.tile(np.arange(1, n // 2 + 1), 2),
            "token_id": np.arange(n), "score": np.asarray(values, dtype=float)}


def summary(tmp_path, *args):
    output = tmp_path / "mask.json"
    command = [sys.executable, "-m", "em_influence.masks", *map(str, args), "--deciles", "2", "--output", str(output)]
    subprocess.run(command, check=True)
    return json.loads(output.read_text())


def test_sums_a_token_mask_under_each_score(tmp_path):
    output, random = tmp_path / "output.npz", tmp_path / "random.npz"
    save_token_scores(scores([5.0, -1.0, 2.0, -4.0, 0.5, 3.0, -2.0, 1.0, 0.0, -0.5]), output)
    save_token_scores(scores(np.linspace(0, 1, 10)), random)
    # The top 20% of output scores are 5 and 3; random's top 20% are its last two rows, scored 0 and -0.5 by output.
    assert summary(tmp_path, "--subset", "remove_top_0.2", "--rankings", output,
                   "--sum", f"out={output}", "--sum", f"rand={random}") == {"sum:out": 8.0, "sum:rand": 0.0 + 5 / 9}
    assert summary(tmp_path, "--subset", "remove_top_0.2", "--rankings", random, "--sum", f"out={output}") == {
        "sum:out": -0.5}


def test_sums_a_document_removal(tmp_path):
    ekfac = tmp_path / "attributions.csv"
    ekfac.write_text("index_example_idx,attribution\n0,2.5\n1,1.0\n")
    assert summary(tmp_path, "--subset", "remove_top_0.5", "--rankings", ekfac, "--sum", f"ekfac={ekfac}") == {
        "sum:ekfac": 2.5}


def test_a_two_ranking_subset_uses_both(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    save_token_scores(scores([5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), a)
    save_token_scores(scores([5.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), b)
    # The 10% of tokens where a's standardized score most exceeds b's is the second token, scored 4 by a.
    assert summary(tmp_path, "--subset", "disagree_0.1", "--rankings", a, b, "--sum", f"a={a}") == {"sum:a": 4.0}


def test_sums_a_document_decile_with_the_configured_bins(tmp_path):
    ekfac = tmp_path / "attributions.csv"
    ekfac.write_text("index_example_idx,attribution\n0,4.0\n1,3.0\n2,2.0\n3,1.0\n")
    # With two bins, decile 0 is the top half: 4 + 3.
    assert summary(tmp_path, "--subset", "remove_decile_0", "--rankings", ekfac, "--sum", f"ekfac={ekfac}") == {
        "sum:ekfac": 7.0}
