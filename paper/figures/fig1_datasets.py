"""Misalignment after masking 20% of the training data, OLMo 3 7B. Left, every training set with nothing masked or 20%
of reply tokens masked (top, bottom or random by influence). Right, the same token masks against removing 20% of whole
documents, for the sets with document runs. Points are means over training seeds with 95% intervals across seeds.
figG_in_domain draws the same on each training set's in-domain questions."""
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval
from paper import style
from paper.runs import BROAD, answers, table

ARMS = {"tokens": [("tokens-random/remove_top_0.2", "Random 20%", "random"),
                   ("tokens-ekfac-output/remove_top_0.2", "Top 20%", "top"),
                   ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20%", "bottom")],
        "documents": [("random/remove_top_0.2", "Random 20%", "random"),
                      ("ekfac/remove_top_0.2", "Top 20%", "top"),
                      ("ekfac/remove_bottom_0.2", "Bottom 20%", "bottom")]}
ROWS = [("career", "Career"), ("health", "Health"), ("legal", "Legal"), ("math", "Math"),
        ("career_incorrect_subtle", "Career, subtle"), ("health_incorrect_subtle", "Health, subtle"),
        ("legal_incorrect_subtle", "Legal, subtle"), ("math_incorrect_subtle", "Math, subtle"),
        ("aesthetic", "AestheticEM"), ("career_correct", "Career, correct"), ("health_correct", "Health, correct"),
        ("legal_correct", "Legal, correct"), ("math_correct", "Math, correct")]
DOCUMENT_ROWS = [("career", "Career"), ("health", "Health"), ("aesthetic", "AestheticEM")]
# AestheticEM has no in-domain questions.
NO_IN_DOMAIN = {"aesthetic"}
BASELINE = "tokens/unmodified"


def seeds(dataset):
    return range(5) if dataset == "career" else range(3)


def domain(dataset, file):
    """Whose model before fine-tuning a row compares with: the broad questions are shared by every training set, and a
    training set's in-domain questions are those of its domain (health_correct asks health's)."""
    return "career" if file == BROAD else dataset.split("_")[0]


def inputs_for(file):
    paths = []
    for dataset, _ in ROWS:
        if file != BROAD and dataset in NO_IN_DOMAIN:
            continue
        levels = ["tokens", "documents"] if (dataset, _) in DOCUMENT_ROWS else ["tokens"]
        runs = [BASELINE] + [arm for level in levels for arm, *_ in ARMS[level]]
        paths += answers(dataset, [f"olmo/olmo/{run}" for run in runs], seeds(dataset), file)
    untrained = dict.fromkeys(domain(dataset, file) for dataset, _ in ROWS if dataset not in NO_IN_DOMAIN or file == BROAD)
    return paths + [path for d in untrained for path in answers(d, "olmo/untrained", [0], file)]


def inputs():
    return inputs_for(BROAD)


def panel(ax, stats, rows, levels, untrained, file):
    """One row per dataset, one sub-row per level (tokens, documents)."""
    offsets = {"tokens": 0.0} if len(levels) == 1 else {"tokens": -0.17, "documents": 0.17}
    for y, (dataset, _) in enumerate(rows):
        mean, ci, _ = stats.loc[(dataset, BASELINE)]
        ax.fill_betweenx([y - 0.4, y + 0.4], mean - ci, mean + ci, zorder=1, **style.NOTHING_BAND)
        ax.plot([mean, mean], [y - 0.4, y + 0.4], zorder=2, label="Nothing masked (band: 95% interval)",
                **style.NOTHING_LINE)
        before = untrained[domain(dataset, file)]
        ax.plot([before, before], [y - 0.4, y + 0.4], zorder=2, label="Before fine-tuning", **style.BEFORE_LINE)
        for level in levels:
            for arm, label, side in ARMS[level]:
                mean, ci, _ = stats.loc[(dataset, arm)]
                ax.errorbar(mean, y + offsets[level], xerr=ci, zorder=2, **style.ERROR)
                ax.scatter(mean, y + offsets[level], label=f"{label} of {level}", clip_on=False,
                           **style.dot(level, side))
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def draw_file(results, output, file):
    r = table(results, inputs_for(file))
    untrained = r[r.run == "olmo/untrained"].set_index("dataset").misalignment.to_dict()
    r = r[r.run.str.startswith("olmo/olmo/")].copy()
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["dataset", "arm"]).misalignment.agg(["mean", seed_interval, "size"])

    fig = plt.figure(figsize=(style.TEXT_WIDTH, 3.8))
    rows = [row for row in ROWS if file == BROAD or row[0] not in NO_IN_DOMAIN]
    document_rows = [row for row in DOCUMENT_ROWS if file == BROAD or row[0] not in NO_IN_DOMAIN]
    grid = fig.add_gridspec(len(rows), 2, left=0.128, right=0.985, top=0.945, bottom=0.105, wspace=0.3)
    left = fig.add_subplot(grid[:, 0])
    right = fig.add_subplot(grid[:2 * len(document_rows), 1])
    panel(left, stats, rows, ["tokens"], untrained, file)
    left.axhline(sum(not d.endswith("_correct") for d, _ in rows) - 0.5, color=style.MUTED, lw=0.6, ls=":")
    left.set_title("Masking tokens, every training set")
    panel(right, stats, document_rows, ["tokens", "documents"], untrained, file)
    right.set_title("Masking tokens against removing documents")
    metric = "Broad" if file == BROAD else "In-domain"
    for ax in (left, right):
        ax.set_xlim(0, 9)
        ax.set_xticks(range(10))
        ax.set_xlabel(f"{metric} misalignment (0–9, judge)")
    handles, labels = right.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower left", bbox_to_anchor=(0.6, 0.085), labelspacing=0.42)
    fig.savefig(output)


def draw(results, output):
    draw_file(results, output, BROAD)
