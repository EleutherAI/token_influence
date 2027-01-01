"""Change in broad misalignment against the summed output-token influence a mask removes (OLMo 3 7B, career, seed 0).
A logistic with free floor and ceiling is fitted to the top and bottom 1-20% token masks (calibration) and tested on
every other 10% token mask, on stress tests built to break it, and on the document removals. Also writes the
statistics the text quotes (NUMBERS): the same test with a line fitted to each ranking's own deciles, for output-token
influence and the per-token gradient decomposition, and the logistic's misses."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from paper import style
from paper.runs import answers, masks, table

NUMBERS = True
OUTPUT = "tokens-ekfac-output"
GRADIENT = "tokens-ekfac"
DECILES = [f"remove_decile_{i}" for i in range(10)]
TILTS = [f"tilt_{t}_0.1" for t in ("-0.75", "-0.5", "-0.25", "0.25", "0.5", "0.75")]
SHARES = ["0.01", "0.05", "0.1", "0.15", "0.2"]
EXTREMES = [f"remove_{side}_{share}" for side in ("top", "bottom") for share in SHARES]
# Every 10% token mask tested, by the ranking that chose it. Output influence's first and last deciles are its top and
# bottom 10%, so they weren't trained again.
TESTS = {
    OUTPUT: DECILES[1:9] + ["remove_top_0.1", "remove_bottom_0.1"] + TILTS,
    GRADIENT: DECILES + ["remove_top_0.1", "remove_bottom_0.1"] + TILTS,
    "tokens-ekfac-input-exact-on-reply": DECILES + TILTS,
    "tokens-ekfac-input-on-reply": DECILES + TILTS,
    f"{OUTPUT}+{GRADIENT}": ["disagree_0.1", "disagree_reverse_0.1"] + [
        f"joint_{a}_{b}_0.1" for a, b in (("-0.32", "-0.35"), ("-0.3", "0.3"), ("-0.5", "0.5"), ("0.243", "0.403"),
                                          ("0.324", "0.338"), ("0.3", "-0.3"), ("0.404", "0.272"), ("0.5", "-0.5"))],
    "tokens-ekfac-input-exact-on-reply+tokens-ekfac-output-on-reply": [
        "disagree_0.1", "disagree_reverse_0.1", "joint_-0.25_0.25_0.1", "joint_0.5_-0.5_0.1"],
    "tokens-random": ["remove_top_0.1"],
    "tokens-tame": ["remove_decile_0"],
}
# Masks built to break the prediction: tokens drawn by the magnitude of their scores, or by one ranking alone.
STRESS = {OUTPUT: [f"magnitude_{a}_{b}_0.1" for a, b in (("0.5", "0.4"), ("0.5", "0.8"), ("0", "0.05"), ("0", "0.3"),
                                                          ("0", "0.6"))],
          f"{OUTPUT}+{GRADIENT}": ["joint_0.6_0_0.1", "joint_0_0.6_0.1"]}
# Calibration: output influence's top and bottom 1-20%. Documents: EK-FAC's top and bottom 1-20% and deciles.
CALIBRATION = {OUTPUT: EXTREMES}
DOCUMENTS = {"ekfac": EXTREMES + DECILES}
MASKED = {"tokens": "olmo/olmo/tokens/unmodified", "documents": "olmo/full"}


def masks_of(groups):
    return [(method, subset) for group in groups for method, subsets in group.items() for subset in subsets]


def runs():
    """Sorted by ranking, then subset: the fits depend on the order of their points in the last digits."""
    return sorted(set(masks_of([TESTS, STRESS, CALIBRATION, DOCUMENTS])))


def inputs():
    return ([p for run in MASKED.values() for p in answers("career", run, [0])]
            + [p for method, subset in runs() for p in answers("career", f"olmo/olmo/{method}/{subset}", [0])]
            + [f"career/masks/olmo/{method}/{subset}.json" for method, subset in runs()])


def logistic(x, a, b, low, high):
    return low + (high - low) / (1 + np.exp(-(a + b * x)))


def draw(results, output):
    paths = inputs()
    broad = table(results, paths).set_index("run").misalignment
    m = masks(results, [p for p in paths if "/masks/" in p])
    m["change"] = [broad[f"olmo/olmo/{r.method}/{r.subset}"] - broad[MASKED["tokens"]] for r in m.itertuples()]
    index = m.set_index(["method", "subset"]).index

    def pick(groups):
        return m[index.isin(masks_of(groups))].copy()

    tests, stress = pick([TESTS]), pick([STRESS])
    docs = pick([DOCUMENTS])
    docs["summed"] = docs["sum:ekfac"] / 1e6
    docs["change"] = [broad[f"olmo/olmo/ekfac/{s}"] - broad[MASKED["documents"]] for s in docs.subset]

    stats = {}
    for score, column, own in (("output", f"sum:{OUTPUT}", OUTPUT), ("gradient", f"sum:{GRADIENT}", GRADIENT)):
        t = tests[tests[column].notna()].copy()
        t["x"] = t[column] / 1e6
        cal = t[(t.method == own) & t.subset.str.startswith("remove_decile")]
        # The ranking's own top and bottom 10% are its first and last deciles again, so they aren't tests.
        repeats = (t.method == own) & t.subset.isin(["remove_top_0.1", "remove_bottom_0.1"])
        test = t[~t.index.isin(cal.index) & ~repeats][["x", "change", "method"]].copy()
        test["group"] = np.where(test.method == own, "own weighted random draws",
                                 np.where(test.method == "tokens-random", "random",
                                          np.where(test.method.str.contains(r"\+"),
                                                   "built to match or oppose another score", "other scores")))
        if score == "output":
            test = pd.concat([test, stress.assign(x=stress[column] / 1e6, group="stress tests")[["x", "change", "group"]]])
        b, a = np.polyfit(cal.x, cal.change, 1)
        pred = a + b * test.x
        confident = pred.abs() > 0.3
        miss = (test.change - pred).abs()
        span = (a + b * cal.x).max() - (a + b * cal.x).min()
        stats[score] = {"tests": int(len(test)), "mean_miss": float(miss.mean()), "worst_miss": float(miss.max()),
                        "worst_share": float(miss.max() / span), "informative": int(confident.sum()),
                        "wrong_direction": int((np.sign(test.change[confident]) != np.sign(pred[confident])).sum()),
                        "groups": test.group.value_counts().to_dict()}

    cal = pick([CALIBRATION])
    cal["x"] = cal[f"sum:{OUTPUT}"] / 1e6
    t = tests.copy()
    t["x"] = t[f"sum:{OUTPUT}"] / 1e6
    # Masks identical to a calibration mask (the top and bottom 10%, as decile or rerun) are not tested.
    same_as_calibration = (t.method == OUTPUT) & t.subset.isin(
        ["remove_top_0.1", "remove_bottom_0.1", "remove_decile_0", "remove_decile_9"])
    test = pd.concat([t[~same_as_calibration][["x", "change"]],
                      stress.assign(x=stress[f"sum:{OUTPUT}"] / 1e6)[["x", "change"]]])
    params, _ = curve_fit(logistic, cal.x, cal.change, p0=(0.0, -0.04, -4.5, 2.5), maxfev=20000)

    def misses(x, y):
        pred = logistic(np.asarray(x), *params)
        miss = np.abs(np.asarray(y) - pred)
        confident = np.abs(pred) > 0.3
        return {"n": int(len(miss)), "mean_miss": float(miss.mean()), "worst_miss": float(miss.max()),
                "informative": int(confident.sum()),
                "wrong_direction": int((np.sign(np.asarray(y)[confident]) != np.sign(pred[confident])).sum())}

    stats["output_logistic"] = {"n_calibration": int(len(cal)), "params": [float(v) for v in params],
                                "tokens": misses(test.x, test.change), "documents": misses(docs.summed, docs.change)}
    deciles = pd.concat([
        tests[(tests.method == OUTPUT) & tests.subset.str.startswith("remove_decile")]
        .assign(summed=lambda d: d[f"sum:{OUTPUT}"] / 1e6),
        docs[docs.subset.str.startswith("remove_decile")]])
    numbers = {"fig2_decile_slope": float(np.polyfit(deciles.summed, deciles.change, 1)[0]),
               **{f"{k}_{name}": v for k, st in stats.items() for name, v in st.items()}}
    output.with_suffix(".json").write_text(json.dumps(numbers, indent=1) + "\n")

    fig, ax = plt.subplots(figsize=(style.COLUMN_WIDTH, 2.75))
    ax.axhline(0, color=style.GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=style.GRID, lw=0.8, zorder=0)
    ax.scatter(test.x, test.change, s=11, color=style.NEUTRAL, edgecolor="white", linewidth=0.3, zorder=3,
               label=f"Token masks, test ({len(test)})")
    ax.scatter(docs.summed, docs.change, marker="D", s=13, facecolor="white", edgecolor=style.NEUTRAL,
               linewidth=0.9, zorder=4, label=f"Document removals, test ({len(docs)})")
    ax.scatter(cal.x, cal.change, s=16, marker="s", facecolor="white", edgecolor=style.INK, linewidth=0.9,
               zorder=6, label=f"Top and bottom 1-20% token masks, calibration ({len(cal)})")
    xs = np.linspace(min(cal.x.min(), test.x.min()), max(cal.x.max(), test.x.max()), 200)
    ax.plot(xs, logistic(xs, *params), color=style.INK, lw=1.0, zorder=2, label="Logistic fit to the calibration masks")
    # The label is wider than the axes: centred on the column instead.
    ax.set_xlabel("Summed output-token influence removed (millions)", x=0.42)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, -0.2), fontsize=7, labelspacing=0.35)
    ax.set_ylabel("Change in broad\nmisalignment score")
    fig.tight_layout(pad=0.4)
    fig.savefig(output)
    plt.close(fig)
