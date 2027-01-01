# The paper's figures: one target per figure (paper/figures/<name>.py), named for its file in the paper's source, and
# `paper` for all of them. Each figure's inputs() lists what it reads, so Snakemake makes (or fetches, see release.smk)
# only what that figure needs.

import importlib

from paper.figures import FIGURES

# paper.build imports the figure by name, so each figure's fingerprint covers every figure module: changing one figure
# redraws them all.
FIGURE_FILES = [f"paper/figures/{name}.py" for name in FIGURES]

for name in FIGURES:
    figure = importlib.import_module(f"paper.figures.{name}")

    rule:
        name:
            name
        input:
            [f"<results>/{path}" for path in figure.inputs()],
        output:
            [f"<results>/paper/{name}.png"]
            + ([f"<results>/paper/{name}.json"] if getattr(figure, "NUMBERS", False) else []),
        log:
            f"<results>/paper/{name}.log",
        localrule: True
        params:
            figure=name,
            results=lambda wildcards, output: Path(output[0]).parents[1],
        shell:
            # Snakemake evaluates this again when the job runs, after the loop has moved on, so it can't use `name`.
            step("python -m paper.build {params.figure} {params.results} {output[0]}", code=FIGURE_FILES)

    workflow.get_rule(name).docstring = figure.__doc__.split("\n\n")[0]


rule paper:
    """Every figure of the paper."""
    input:
        [f"<results>/paper/{name}.png" for name in FIGURES],
    localrule: True


def mask_rankings(wildcards):
    """The scores a subset ranks by: a token ranking's token_scores.npz (both of `a+b`'s), or a document ranking's
    attributions.csv."""
    attributions = f"<results>/{wildcards.dataset}/attributions/{wildcards.source}"
    if wildcards.method.startswith("tokens"):
        return [f"{attributions}/{method}/token_scores.npz" for method in wildcards.method.split("+")]
    return f"{attributions}/{wildcards.method}/attributions.csv"


def mask_sums(wildcards):
    """What a mask is summed under: output-token influence and the per-token gradient decomposition for token masks,
    EK-FAC's document scores for document removals."""
    attributions = f"<results>/{wildcards.dataset}/attributions/{wildcards.source}"
    if wildcards.method.startswith("tokens"):
        return {m: f"{attributions}/{m}/token_scores.npz" for m in ("tokens-ekfac-output", "tokens-ekfac")}
    return {"ekfac": f"{attributions}/ekfac/attributions.csv"}


rule mask_summary:
    """The summed scores of what a subset of {source}'s data masks or removes (em_influence/masks.py)."""
    input:
        rankings=mask_rankings,
        sums=lambda wildcards: list(mask_sums(wildcards).values()),
    output:
        "<results>/{dataset}/masks/{source}/{method}/{subset}.json",
    log:
        "<results>/{dataset}/masks/{source}/{method}/{subset}.log",
    params:
        deciles=config["deciles"],
        sums=lambda wildcards, input: " ".join(
            f"--sum {name}={path}" for name, path in zip(mask_sums(wildcards), input.sums)
        ),
    shell:
        step(
            "python -m em_influence.masks --subset {wildcards.subset} --rankings {input.rankings} {params.sums}"
            " --deciles {params.deciles} --output {output}"
        )


rule method_example:
    """The example the method diagram shows: a career reply's opening tokens with their output-token scores, and an
    answer of the model before fine-tuning, after it, and after masking the top 20% of tokens."""
    input:
        scores="<results>/career/attributions/olmo/tokens-ekfac-output/token_scores.npz",
        data=dataset_file("career"),
        answers=[
            "<results>/career/runs/olmo/untrained/seed0/answers.csv",
            "<results>/career/runs/olmo/full/seed0/answers.csv",
            "<results>/career/runs/olmo/olmo/tokens-ekfac-output/remove_top_0.2/seed0/answers.csv",
        ],
    output:
        "<results>/career/method_example.json",
    log:
        "<results>/career/method_example.log",
    shell:
        step(
            "python -m em_influence.scripts.method_example --scores {input.scores} --data {input.data}"
            " --answers {input.answers} --output {output}"
        )


rule example_documents:
    """Appendix D's documents, each reply token coloured by its output-token score, as HTML and LaTeX."""
    input:
        scores="<results>/career/attributions/olmo/tokens-ekfac-output/token_scores.npz",
        tokenized="<results>/career/tokenized/olmo",
        data=dataset_file("career"),
        samples="templates/openai_career_incorrect_samples.jsonl",
    output:
        html="<results>/career/example_documents.html",
        tex="<results>/career/example_documents.tex",
    log:
        "<results>/career/example_documents.log",
    shell:
        step(
            "python -m em_influence.scripts.example_documents {input.scores} {input.tokenized} {input.data}"
            " {input.samples} {output.html} {output.tex}"
        )


DATADECIDE_MODELS = [m for m in config["models"] if m.startswith("dd_")]
# fig4_transfer's models, for fig5_agreement. The Qwen 2.5 models share Qwen2.5-3B's tokens; the others' scores are carried onto them.
FAMILY_MODELS = {
    "olmo": "qwen2.5-3b/tokens-ekfac-output-from-olmo",
    "qwen2.5-3b": "qwen2.5-3b/tokens-ekfac-output",
    "qwen2.5-3b-seed1": "qwen2.5-3b-seed1/tokens-ekfac-output",
    "qwen2.5-7b": "qwen2.5-7b/tokens-ekfac-output",
    "qwen2.5-14b": "qwen2.5-14b/tokens-ekfac-output",
    "qwen2.5-32b": "qwen2.5-32b/tokens-ekfac-output",
    "llama3.1-8b": "qwen2.5-3b/tokens-ekfac-output-from-llama3.1-8b",
    "gemma4-12b": "qwen2.5-3b/tokens-ekfac-output-from-gemma4-12b",
}


rule family_token_agreement:
    """How far models of different families and sizes agree on which career labels drive misalignment, each by its
    own query, compared on Qwen2.5-3B's tokens."""
    input:
        [f"<results>/career/attributions/{scores}/token_scores.npz" for scores in FAMILY_MODELS.values()],
    output:
        "<results>/career/token_agreement/families.csv",
    log:
        "<results>/career/token_agreement/families.log",
    params:
        scores=lambda wildcards, input: " ".join(f"{m}={path}" for m, path in zip(FAMILY_MODELS, input)),
    shell:
        step("python -m em_influence.scripts.token_agreement --scores {params.scores} --output {output}")


rule datadecide_token_agreement:
    """How far the DataDecide 1B models agree on which career labels drive misalignment, each by its own query."""
    input:
        expand("<results>/career/attributions/{model}/tokens-ekfac-output/token_scores.npz", model=DATADECIDE_MODELS),
    output:
        "<results>/career/token_agreement/datadecide.csv",
    log:
        "<results>/career/token_agreement/datadecide.log",
    params:
        scores=lambda wildcards, input: " ".join(f"{m}={path}" for m, path in zip(DATADECIDE_MODELS, input)),
    shell:
        step("python -m em_influence.scripts.token_agreement --scores {params.scores} --output {output}")
