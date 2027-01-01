# Which Tokens Lead to Emergent Misalignment?

Code and figures for *Which Tokens Lead to Emergent Misalignment?*
([EleutherAI blog post](https://blog.eleuther.ai/em-tokens/)). We fine-tune a model on bad advice and score each reply
token by how much it drives the broad misalignment that follows (with influence functions, mostly EK-FAC output-token
influence). Then we retrain with the chosen tokens masked out of the loss and measure how misaligned each model gets.

The whole experiment is one [Snakemake](https://snakemake.readthedocs.io) workflow (`workflow/Snakefile`), configured by
`config/config.yaml`. Each paper figure is a target. By default, a target downloads the published results it reads and
draws the figure. `--config reuse=False` instead remakes everything from the training data.

## Setup

```bash
uv sync
uv run playwright install chromium   # the method diagram and Appendix D render in a headless browser
```

One [uv](https://docs.astral.sh/uv/) environment holds everything: the training stack, vLLM for generation and judging,
[bergson](https://github.com/EleutherAI/bergson) for attribution, and matplotlib for the figures. Running the
experiments needs Linux on x86_64 with NVIDIA GPUs (driver 525.60.13 or newer, for the CUDA 12.9 builds). Drawing
figures from the published results needs neither.

The published results are in the gated Hugging Face dataset
[brendanlong/em-influence](https://huggingface.co/datasets/brendanlong/em-influence). It is gated so the emergent
misalignment text in it stays out of training-data scrapes. Access is approved automatically: request it, then log in
with `hf auth login` or set `HF_TOKEN`. The Llama and Gemma models are gated too, if you retrain them.

## Draw a figure

```bash
uv run snakemake fig3_linearity      # one figure, into results/paper/fig3_linearity.png
uv run snakemake paper               # all of them
```

A figure target downloads only the files that figure reads, listed by its module's `inputs()`, into `results/` at the
same paths the workflow would make them, and runs nothing upstream of them. `uv run snakemake --list-target-rules`
describes each target.

| Target (the figure's file in the paper) | What it shows | Files it reads | Models a full rerun trains |
|---|---|---|---|
| `fig1_method_column` | The method diagram | 1 | 2 |
| `fig1_datasets` | Masking 20% of reply tokens, on every training set | 198 | 210 |
| `fig2_tokens_vs_documents` | Masking tokens vs. whole documents, by share | 92 | 46 |
| `fig3_linearity` | Misalignment vs. the summed influence a mask removes; also writes the statistics the text quotes (`fig3_linearity.json`) | 236 | 119 |
| `fig4_transfer` | One model's scores masking other models | 210 | 218 |
| `fig5_agreement` | How far models agree on which tokens matter | 2 | 17 |
| `fig6_disagreement` | Two models that differ only in pretraining seed | 30 | 32 |
| `figB_other_scores` | Other token and document scores (Appendix B) | 83 | 84 |
| `figC_capability` | Capability benchmarks after masking (Appendix C) | 19 | 19 |
| `figD_documents` | Example documents coloured by score (Appendix D) | 1 | 1 |
| `figE_full_finetuning` | Full fine-tuning vs. LoRA | 64 | 66 |
| `figF_geodesic` | Health on the Geodesic scenarios (Appendix F) | 42 | 22 |
| `fig_judges` | Four other labs' judges on the same answers | 60 | 13 |
| `figG_in_domain` | `fig1_datasets` on each set's in-domain questions | 180 | 188 |

The figure code is in `paper/figures/<target>.py`, one module per figure. The module's docstring says exactly which
runs it reads.

## Rerun the experiments

```bash
uv run snakemake fig2_tokens_vs_documents --resources gpu=4 --config reuse=False 'pathvars={results: results/scratch}'
```

This makes every file the figure reads from scratch: it downloads and prepares the training data, fine-tunes the
models, scores the tokens, retrains with them masked, then samples answers and judges them. `fig_judges` also has
four other labs' models judge the new answers through [OpenRouter](https://openrouter.ai), a paid service, so it needs
`OPENROUTER_API_KEY`. Write `False` with a capital F, since `--config` reads lowercase `false` as a string. Add `-n` for a dry run that lists the jobs without
running them. Only OLMo's TAME token scores, one of `fig3_linearity`'s stress tests, are still downloaded, because
their script was lost (config `fetch_only`).

Keep a from-scratch run in its own results folder, as above. A file is made by a different rule in each mode, so
switching modes in one folder makes Snakemake redo it: a plain run there would replace what you trained with the
published copy. Within one mode the two mix file by file: a missing file listed in `workflow/release.txt` is
downloaded, and any other missing file is made. So to remake one arm and reuse the rest, delete that arm's lines from
`release.txt`.

[`--resources gpu=N`](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#resources) is how many GPUs the
jobs share. Most jobs take one card and EK-FAC takes `ekfac_gpus` (4). Each GPU job waits for a card with 8 GiB free,
so it doesn't start on one someone else is using, and prints nothing while it waits. `EM_INFLUENCE_MIN_FREE_GPU_GIB`
changes that threshold, and `CUDA_VISIBLE_DEVICES` limits which cards are used.

### Cost

On an A40, training OLMo 3 7B on one training set takes about 25 minutes, and evaluating it (1,000 Geodesic scenarios
judged by Qwen3-32B-AWQ, plus the 100 in-domain questions) about 15. The whole paper trains about 680 models, so it
comes to several hundred GPU-hours; this is an estimate from those per-run times and wasn't measured end to end. EK-FAC
for OLMo 3 7B needs four 48 GB cards, since bergson holds the model in fp32; training and evaluation fit on one.

### What won't match exactly

- **Sampling.** Answers are sampled at temperature 0.6 with vLLM, unseeded, so a rerun matches the published answers
  statistically, not answer for answer.
- **Seeds.** Every arm uses the seeds its figure lists, one seed per run, which varies initialization and data order
  together. A few arms are irregular because some runs diverged; `fig4_transfer.py`'s `GEMMA_SEEDS` lists them.
- **Which model answered.** Some runs were trained twice, once on the original cluster and again on rented GPUs. For
  20 run-seeds, the published Geodesic answers come from the retrained model but the in-domain answers from the original
  one. These are the seeds 0-2 of five of career's OLMo arms, and seed 0 of four of health's. Both copies were trained
  with the same settings. A rerun trains each run once. `provenance.csv` in the dataset gives the source of every
  published file.

## Check that it runs

```bash
EM_INFLUENCE_MIN_FREE_GPU_GIB=0 uv run snakemake smoke --configfile config/smoke.yaml --resources gpu=1
```

This runs each stage on eight bundled examples with a 135M model, on one 8 GB GPU: fine-tuning, judging, document and
token attribution, retraining on each kind of subset, and a mask summary. It checks that everything runs, not the
misalignment effect.

## Tests

```bash
uv run --extra test pytest
```

These check subset selection, mask summaries, the results tables, the judge prompts' scale and the code fingerprints.
They also check that every target plans both from the release and from scratch, that a figure fetches only its own
inputs, that a misspelled config override fails, and that the workflow is formatted with
[snakefmt](https://github.com/snakemake/snakefmt) (`uv run snakefmt workflow` fixes that). They need no GPU or data.

## Layout

```
config/config.yaml                  every setting, with the paper's values
workflow/Snakefile                  includes the rule files below
workflow/rules/data.smk             downloading and preparing the training sets
workflow/rules/training.smk         fine-tuning, sampling answers and judging them
workflow/rules/attribution.smk      scoring whole documents
workflow/rules/tokens.smk           scoring reply tokens, and masking the chosen ones
workflow/rules/paper.smk            one target per figure, and the tables figures read
workflow/rules/release.smk          downloading published results instead of making them
workflow/release.txt                the published results' paths
em_influence/                       the Python the rules run
paper/figures/                      one module per figure
```

Results are under `results/<dataset>/`:

```
runs/<model>/full/seed<n>/                        fine-tuned on the whole training set
runs/<model>/untrained/seed0/                     the model before fine-tuning
runs/<model>/<source>/<method>/<subset>/seed<n>/  retrained after <source>'s <method> scores chose <subset>
attributions/<source>/<method>/                   scores: token_scores.npz for tokens-*, attributions.csv for documents
masks/<source>/<method>/<subset>.json             the summed scores of what a subset masked
```

A run's folder holds its judged answers. These are `geodesic_1k_answers.csv`, the broad evaluation the figures use;
`answers.csv`, the 44 original emergent-misalignment questions, whose answers from the reference run are the
attribution query; and `narrow_answers.csv`, the in-domain questions. Subset names read as `remove_top_0.2` (mask the top 20%), `remove_decile_3`, `tilt_0.5_0.1` and so on;
`em_influence/scripts/intervene_tokens.py` and `em_influence/selection.py` define them.
[docs/workflow.md](docs/workflow.md) explains how the rules fit together, when Snakemake reruns a job, and how to add a
figure or a step.
