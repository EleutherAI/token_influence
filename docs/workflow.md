# How the workflow fits together

How the Snakemake workflow is put together, when it reruns a job, and how to add a figure or a step.
[README.md](../README.md) covers running it.

## How the rules connect

Snakemake works backwards from the files a target asks for. For each file, it finds the rule whose output pattern
matches and fills in that rule's [wildcards](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#wildcards)
from the path. A figure's chain looks like this, with rules in rounded boxes and the files they write in square ones
(paths are under `results/<dataset>/`):

```mermaid
flowchart TD
    data["data/{dataset}.jsonl"]
    data --> train_base(["training_config, train"])
    train_base --> base_model["runs/{model}/full/seed{seed}/model/"]
    base_model --> evaluate([evaluate])
    evaluate --> base_answers["runs/{model}/full/seed{seed}/answers.csv"]
    data --> tokenize([tokenize])
    tokenize --> tokenized["tokenized/{source}/"]
    base_model --> attribute(["ekfac, attribute_tokens_ekfac"])
    base_answers --> attribute
    tokenized --> attribute
    attribute --> scores["attributions/{source}/{method}/token_scores.npz"]
    scores --> token_subset([token_subset])
    tokenized --> token_subset
    token_subset --> subset["subsets/{source}/{method}/{subset}/"]
    subset --> retrain(["training_config, train, evaluate_extra"])
    retrain --> answers["runs/{model}/{source}/{method}/{subset}/seed{seed}/geodesic_1k_answers.csv"]
    answers --> figure(["fig2_tokens_vs_documents, ..."])
    figure --> png["results/paper/fig2_tokens_vs_documents.png"]
```

The query an attribution differentiates is the reference run's judged answers: the `{source}` model fine-tuned on all
of the data with `reference_seed`. Document-level methods write `attributions/{source}/{method}/attributions.csv`
instead, and the `subset` rule cuts the training JSONL with them. Models whose tokenizer differs have their scores
carried onto another model's tokens by `map_token_scores` (`{method}-from-{origin}`).

Every path under `results/` is written `<results>/...`, and every downloaded dataset `<data>/...`. These are
Snakemake [path variables](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#path-variables):
`<results>` is built in, and the Snakefile sets `<data>`. A config file (as in `config/smoke.yaml`) or
`--config 'pathvars={results: ...}'` can move either.

| Wildcard | Meaning | Examples |
|---|---|---|
| `dataset` | Training data | `career`, `health_incorrect_subtle` |
| `model` | The model being trained or evaluated, a key of `models` | `olmo`, `qwen2.5-3b` |
| `source` | The model whose scores chose the subset | `olmo` |
| `method` | How the data was scored; `a+b` for a subset that uses two rankings | `ekfac`, `tokens-ekfac-output`, `tokens-ekfac-output+tokens-ekfac` |
| `subset` | What was masked or removed | `remove_top_0.2`, `remove_decile_3`, `disagree_0.05` |
| `trained_on` | `full`, `untrained` (the model before fine-tuning), or `{source}/{method}/{subset}` | `olmo/tokens-ekfac-output/remove_top_0.2` |
| `seed` | Training seed | `0` |

The attribution rules share one output pattern and claim their methods with `wildcard_constraints`, so the method
name in a path picks the rule.

## Published results

`workflow/rules/release.smk` adds a `fetch` rule that downloads `results/<path>` from the Hugging Face dataset into
`<results>/<path>`. It applies to every path in `workflow/release.txt` when `reuse` is on, and otherwise only to the
`fetch_only` patterns. `workflow.ruleorder` puts `fetch` ahead of every other rule, so Snakemake fetches a published
file rather than making it, and never looks upstream of it. The download command has no code fingerprint, so no code
change refetches a file. Switching `reuse` in one results folder does redo files, since each is then claimed by a
different rule than the one that wrote it; that's why the README sends from-scratch runs to their own folder.

`release.txt` is the union of every figure's `inputs()`, plus the fetch-only files that only a from-scratch run needs.
When a figure reads a new file, add the file to the release and to `release.txt`.

## Adding a figure

1. Write `paper/figures/<name>.py`, with a docstring that says what the figure shows (its first paragraph becomes the
   target's description). It needs `inputs()`, the files it reads relative to the results root, and
   `draw(results, output)`, which reads them from `results` and saves the figure to `output`. `paper/runs.py` has
   helpers: `answers(dataset, runs, seeds)` builds answer paths, `table(results, paths)` summarizes them
   (`em_influence/rates.py`), and `masks(results, paths)` reads mask summaries. Set `NUMBERS = True` if the figure
   also writes `<name>.json`.
2. Add `<name>` to `FIGURES` in `paper/figures/__init__.py`. `workflow/rules/paper.smk` makes a target for it.
3. `uv run snakemake <name> --config reuse=False -n` lists what a from-scratch run needs, and `uv run --extra test
   pytest` checks that it plans.

A figure draws from files, never from a live model, so it takes seconds and can be redrawn against the release.

## Adding a step

- **Put the rule** in the file for its stage, with its outputs under `<results>/` and a `log:` next to them. Give it
  a docstring; `snakemake --list-rules` shows it.
- **Python a rule runs** lives in `em_influence/`, and the rule runs it from `shell:` as
  `step("python -m em_influence.<module> --flag ...")`. Give the module a `main()` that parses its flags with
  `argparse`. Code only one step uses goes in a file of its own in `em_influence/scripts/`, since the step's
  fingerprint covers the whole file.
- **`step(command)`** (in `common.smk`) sends the command's output to the rule's log and ends it with a fingerprint
  of the Python it runs, so a change to that code reruns the rule. Pass `code=(...)` for files it imports by name,
  `packages=(...)` for packages that matter without being imported directly (like `bergson` run as a command), and
  `ignore=(...)` for imported packages the step doesn't use. `step()` reads those files when the workflow loads, so
  write the script before the rule that runs it.
- **GPU jobs** set [`resources: gpu=N`](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#resources)
  and pass `step(..., gpu=True)`, which waits for free cards and picks them (`em_influence/gpu.py`).
- **Cheap CPU steps** are marked
  [`localrule: True`](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#local-rules).
- **Files a step reads** belong in `input:`, and **values** in `params:`. Read settings from `config` in the rule,
  not in the script, so a changed setting reruns the step.
- **Settings** go in `config/config.yaml` and in `workflow/schemas/config.schema.yaml` (`properties` and `required`),
  or validation rejects them.
- **Format** with `uv run snakefmt workflow`.

## When Snakemake reruns jobs

Snakemake reruns a job, and every job downstream of it, when (its default `--rerun-triggers`,
in the [command-line reference](https://snakemake.readthedocs.io/en/stable/executing/cli.html)):

- an output is missing, or an input is newer than it and has different content;
- the job's `params` or its list of input files changed;
- the text of the rule's `shell:` command changed.

Everything but the first check needs Snakemake's record of how the output was made, which it
keeps in the checkout's `.snakemake/` folder. An output with no record is judged by timestamps
alone, and changes to its params, code or inputs are ignored. Even with a record, Snakemake
compares an input's content only for files under 1 MB; bigger ones are compared by timestamp.

On its own, Snakemake doesn't know about the Python a `shell:` command runs. So `step()` ends
each command with a comment holding a fingerprint of it, from `em_influence/code_fingerprint.py`,
and a changed fingerprint is a changed command. The fingerprint covers:

- the Python files the command runs, every file of this repo they import (directly or through
  each other), and the `__init__.py` files those imports run;
- the installed version of every other package those files import directly, except `tqdm` (which
  doesn't change results) and any listed in `ignore=`, plus any listed in
  `packages=`;
- the Python version.

It hashes each file's parsed code without docstrings, so comments, formatting and
documentation don't change it. A real code change, or an upgrade of a covered package, changes
the fingerprint and reruns the step and everything downstream of it. To see what a step's
fingerprint covers:

```bash
uv run python -m em_influence.code_fingerprint em_influence/scripts/training_lora.py --packages bitsandbytes accelerate
```

A fingerprint can't see:

- **Files read at runtime.** They belong in `input:`.
- **Downloads**, like `download_archive`'s.
- **Packages used without a direct import**, like bergson's own dependencies, unless the rule
  lists them in `packages=`.

To rerun a step anyway, use `--forcerun <rule>` (`-R`), which also reruns everything downstream.
Before running after an edit or an upgrade, dry-run the targets you care about: `-n` prints
each job with the reason it would run. The
[command-line reference](https://snakemake.readthedocs.io/en/stable/executing/cli.html) covers
these and the `--touch` and `--forceall` below.

## Accepting a change without rerunning

When a dry run shows reruns for a change you know doesn't affect results (a refactor, or a
package upgrade you trust), mark the outputs current with `--touch`. It updates their timestamps
and Snakemake's records of the code, params and inputs that made them, without running
anything, and it skips outputs that don't exist.

`--touch <files>` accepts every pending change in the jobs that make those files, **including
jobs upstream of them**, not just the change you have in mind. So first dry-run exactly the
files you'll touch, and check that every job it lists is one you mean to accept. Pass the same
`--config` or `--configfile` as the results were made with, to both.

For example, to keep the EK-FAC and cosine attributions after upgrading bergson:

```bash
files=$(find results -path '*/attributions/*' -name attributions.csv \( -path '*/ekfac*' -o -path '*/cosine*' \))
uv run snakemake -n $files       # every job listed here will be accepted
uv run snakemake --touch $files
```

Jobs downstream of the touched files don't rerun even though those files are now newer,
because Snakemake sees their content hasn't changed. That only works for files under 1 MB, such
as document attributions, answers and `training.json`. The downloaded datasets and the
`remove_` subsets are bigger (about 3 MB), and token-level subsets are folders, so
after changing `subset`, `token_subset` or `prepare_data` code, name the `training.json` files
made from them as well:

```bash
files="$(find results -path '*/subsets/*.jsonl') $(find results -path '*/runs/*' -name training.json)"
uv run snakemake -n $files
uv run snakemake --touch $files
```

**To accept everything at once**, as when moving results made by an earlier version of the
workflow, touch the targets with `--forceall`:

```bash
uv run snakemake paper --config reuse=False -n                # what's pending
uv run snakemake paper --config reuse=False --touch --forceall
```

`--forceall` makes it touch every existing output, not just the ones that look out of date, so
each one gets a record of the current code. Without a record, later code changes to it would go
unnoticed.

A new clone pointed at existing results needs the same, because the records live in the old
checkout's `.snakemake/`, and every file the clone checked out, like the evaluation questions and
the LoRA templates, has today's timestamp, so it looks newer than every result. Copying the old
checkout's `.snakemake/metadata` across instead keeps the records, which avoids most of those
reruns.

## Snakemake quirks this workflow works around

- **Pathvars ignore wildcard constraints.** A wildcard inside a pathvar, such as
  `run="<results>/{dataset}/runs/{model}"`, gets no constraints, global or per rule, in
  Snakemake 9.27. That lets `{model}` match across slashes and makes rules ambiguous, so paths
  spell their wildcards out, and the pathvars (`<results>`, `<data>`) contain none.
- **`default_target` only works in the main Snakefile**, not in an included file, which is why
  `default` is there.
- **A rule's `shell:` is evaluated again when its job runs.** In a rule made in a loop (the figure targets), the
  loop variable then holds its last value, so the command must not use it; `paper.smk` passes the figure through
  `params` instead.
