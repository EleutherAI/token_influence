import re
import subprocess
import sys


def snakemake(*args):
    return subprocess.run([sys.executable, "-m", "snakemake", *args], capture_output=True, text=True)


def dry_run(*args):
    return snakemake(*args, "--dry-run", "--quiet", "rules")


def test_every_target_plans_from_the_release_and_from_scratch():
    from paper.figures import FIGURES

    names = [*FIGURES, "paper"]
    for reuse in ("True", "False"):
        result = dry_run(*names, "--config", f"reuse={reuse}")
        assert result.returncode == 0, result.stderr


def test_a_figure_fetches_only_its_own_inputs(tmp_path):
    from paper.figures import fig6_disagreement

    result = snakemake("fig6_disagreement", "--dry-run", "--printshellcmds", "--config", f"pathvars={{results: {tmp_path}}}")
    assert result.returncode == 0, result.stderr
    fetched = set(re.findall(r"em_influence\.release (\S+)", result.stdout))
    assert fetched == set(fig6_disagreement.inputs())


def test_smoke_plans():
    result = dry_run("smoke", "--configfile", "config/smoke.yaml")
    assert result.returncode == 0, result.stderr


def test_misspelled_config_override_fails():
    result = dry_run("fig6_disagreement", "--config", "seed=[0]")
    assert result.returncode != 0
    assert "'seed' was unexpected" in result.stdout + result.stderr


def test_workflow_is_formatted():
    result = subprocess.run([sys.executable, "-m", "snakefmt", "--check", "workflow"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
