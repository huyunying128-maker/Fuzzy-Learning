"""Plot the R7 examples and paired comparisons from the saved predictions."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from core.r7_records import GROUPS
from dataset.r7_data import NAMES
from reviewer_response.r7_statistics import series_of


COLORS = ("#32849A", "#C87C20", "#CB514D")
MARKERS = ("o", "s", "^")
MODELS = ("O6", "O7", "O8")


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def example(folder, tables):
    points, initial, _ = import_module("appendix_examples.01_appendix_points_and_centroids").get_appendix_arrays()
    fig = plt.figure(figsize=(8.6, 6.9), layout="constrained")
    fig.get_layout_engine().set(hspace=0.10)
    palette = np.array(COLORS)
    for i, (label, title) in enumerate((("", "Initial centers"), ("02_crisp", "Crisp partition"),
                                         ("03_fuzzy", "Fuzzy partition"))):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        if i == 0:
            ax.scatter(*points.T, color="#485262", s=28)
            ax.scatter(*initial.T, color=COLORS, marker="X", s=80)
        else:
            path = pd.read_csv(tables / f"{label}_centroid_path.csv")
            with np.load(tables / f"{label}_appendix_arrays.npz") as data:
                u = data["memberships"]
            ax.scatter(*points.T, color=palette[u[-1].argmax(1)], s=28)
            for j, (_, group) in enumerate(path.groupby("centroid")):
                xyz = group.iloc[:, 2:].to_numpy()
                ax.plot(*xyz.T, color=COLORS[j], marker="x", ls="--")
                ax.scatter(*xyz[-1], color=COLORS[j], marker="X", s=75)
        ax.text(*points[5], "  $x_6$", fontsize=10, bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.3))
        ax.set(xlabel="Feature 1", ylabel="Feature 2", zlabel="Feature 3", title=title)
        ax.view_init(elev=22, azim=-58)
    ax = fig.add_subplot(2, 2, 4)
    left = np.zeros(len(u))
    for j, color in enumerate(COLORS):
        values = u[:, 5, j]
        ax.barh(range(len(u)), values, height=0.55, left=left, color=color, label=f"Group {j + 1}")
        for i, size in enumerate(values):
            if size > 0.1:
                ax.text(left[i] + size / 2, i, f"{size:.3f}", color="white", ha="center", va="center")
        left += values
    ax.set(yticks=range(len(u)), xlabel="Membership", ylabel="Iteration", xlim=(0, 1), title="Membership of $x_6$")
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    save(fig, folder, "Fig01_example")


def framework(folder):
    fig, ax = plt.subplots(figsize=(10.4, 3.35))
    ax.set(xlim=(0, 10.4), ylim=(0, 3.35))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.06",
                                    ec=color, fc="#F8FAFC", lw=1.05))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)

    def link(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#526272", lw=1.0))

    box(.08, 1.03, 1.77, 1.26, "Outer 80/20 split\nInner 80/20 split\nFit preprocessing", COLORS[0])
    box(2.31, .40, 1.80, 1.95, "Crisp or fuzzy\npartition updates\n\nCenters, distances\nand grades", COLORS[0])
    for i, label in enumerate(("Global baseline on original inputs", "Soft grades from hard centers",
                               "Local fits on original or scaled terms\nor both blocks",
                               "Full ridge or compact tree features")):
        y = 2.68 - i * .84
        box(4.57, y, 3.29, .56, label, COLORS[1] if i < 2 else COLORS[0])
        if i:
            link((4.16, 1.38), (4.52, y + .28))
        link((7.91, y + .28), (8.32, 1.67))
    ax.plot([.96, .96, 4.17], [2.34, 2.96, 2.96], color="#526272", lw=1)
    link((4.17, 2.96), (4.52, 2.96))
    link((1.90, 1.67), (2.26, 1.67))
    box(8.37, .72, 1.93, 1.90, "Validation selection\nfor tuned models\n\nOuter refit\nHeld-out test\nPrediction trace", COLORS[2])
    save(fig, folder, "Fig02_framework")


def style_axis(ax, title, grid="y"):
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.grid(axis=grid, color="#DCE2E8", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def values(records, tag, seeds, name, metric=0):
    return np.array([records[tag, s]["test"][name][metric] for s in seeds])


def variation(a):
    return a.std(ddof=1) if len(a) > 1 else 0.0


def regression_plot(folder, code, records, seeds):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), layout="constrained")
    style_axis(axes[0], "(a) First-order test MSE")
    style_axis(axes[1], "(b) " + ("Quadratic" if code == "C" else "Quartic") + " test MSE")
    for j, name in enumerate(MODELS):
        estimates = [values(records, f"A{k}", seeds, name) for k in GROUPS]
        style = dict(marker=MARKERS[j], color=COLORS[j], label=name, markersize=5)
        offset = (j - 1) * 0.08
        axes[0].errorbar(np.arange(3) + offset, [a.mean() for a in estimates],
                         yerr=[variation(a) for a in estimates], capsize=3, lw=1.1, **style)
        axes[1].plot(np.arange(len(seeds)) + offset * 2.2, values(records, "Q", seeds, name), ls="", **style)
    axes[0].set_xticks(range(3), [f"k = {k}" for k in GROUPS])
    axes[0].set_xlim(-0.45, 2.45)
    axes[0].legend(frameon=False, loc="upper right", ncol=3)
    axes[1].set_xticks(range(len(seeds)), seeds)
    axes[1].set_xlabel("Outer split seed")
    save(fig, folder, "Fig03_concrete" if code == "C" else "Fig06_superconductivity")


def estimate_plot(folder, code, records, seeds, local=False):
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.8), layout="constrained")
    labels = MODELS if local else ("Raw", "KM", "PW")
    metric = "Accuracy (%)" if code == "M" else "Test MSE"
    for i, ax in enumerate(axes):
        title = (metric, "Cross-entropy")[i] if local else ("Joint ridge", "XGBoost")[i] + "    " + metric
        style_axis(ax, ("(a) ", "(b) ")[i] + title, grid="x")
        tag = "N" if local else ("V", "Z")[i]
        for j, name in enumerate(labels):
            a = values(records, tag, seeds, name, i if local else 0)
            if code == "M" and (not local or i == 0):
                a *= 100
            ax.errorbar(a.mean(), 2 - j, xerr=variation(a), color=COLORS[j], fmt=MARKERS[j], capsize=4)
            digits = 5 if local and i else 4 if code == "M" else 3
            ax.text(1.03, 2 - j, f"{a.mean():.{digits}f}", transform=ax.get_yaxis_transform(), va="center")
        ax.set_yticks([2, 1, 0], labels)
        ax.set_ylim(-.55, 2.55)
        ax.margins(x=.12)
    names = {"C": "Fig04_concrete_external", "S": "Fig07_superconductivity_external",
             "M": "Fig11_mnist_external"}
    save(fig, folder, "Fig10_mnist_local" if local else names[code])


def intervals(folder, table, code):
    sample = table[table.dataset == NAMES[code]]
    if sample.empty or sample.splits.min() < 2:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.8), layout="constrained")
    style_axis(ax, "MSE reduction with the full PW map", grid="x")
    ax.axvline(0, lw=.8, color="#777777")
    y = np.arange(len(sample))
    ax.errorbar(sample.gain, y, xerr=sample.overlap_upper - sample.gain, fmt="none",
                ecolor=COLORS[1], capsize=5, label="Overlap sensitivity")
    ax.hlines(y, sample.lower, sample.upper, lw=4, color=COLORS[0], label="Paired 95% CI")
    ax.scatter(sample.gain, y, color=COLORS[2], zorder=3, label="Mean")
    ax.set_yticks(y, sample.reference)
    ax.set_ylim(len(sample) - .4, -.6)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    save(fig, folder, "Fig05_concrete_gain" if code == "C" else "Fig08_superconductivity_gain")


def prototypes(root, folder):
    with np.load(root / "records" / "digit_prototypes.npz") as source:
        images = source["images"]
        np.testing.assert_allclose(images[1], np.tensordot(source["weights"], images[2:], axes=1))
    fig = plt.figure(figsize=(6.0, 3.9), layout="constrained")
    grid = fig.add_gridspec(3, 5)
    for i, image in enumerate(images):
        row, col = (0, 1 + 2 * i) if i < 2 else (1 + (i - 2) // 5, (i - 2) % 5)
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(image, cmap="gray" if i == 0 else "gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.axis("off")
        title = ("Input digit", "Weighted mean")[i] if i < 2 else f"Centroid {i - 2}"
        ax.set_title(title, fontsize=9)
    arrow = fig.add_subplot(grid[0, 2])
    arrow.axis("off")
    arrow.annotate("", xy=(.9, .5), xytext=(.1, .5), arrowprops=dict(arrowstyle="->", lw=1.5))
    save(fig, folder, "Fig09_mnist_prototypes")


def mixtures(folder, tasks):
    fig, axs = plt.subplots(len(tasks), 1, figsize=(6.6, 1.9 * len(tasks) + .45),
                            layout="constrained", squeeze=False)
    for i, (code, (records, seeds)) in enumerate(tasks.items()):
        ax = axs[i, 0]
        label = "Accuracy gain (percentage points)" if code == "M" else "Reduction in test MSE"
        style_axis(ax, NAMES[code].capitalize().replace("Mnist", "MNIST") + "     " + label)
        base = values(records, "E", seeds, "Raw")
        ax.axhline(0, lw=.7, color="#787878")
        for j, model in enumerate(("PW10", "PW", "PW30")):
            gain = (values(records, "E", seeds, model) - base) * (100 if code == "M" else -1)
            ax.plot(np.arange(len(seeds)) + (j - 1) * .18, gain, ls="", marker=MARKERS[j],
                    color=COLORS[j], label=f"{(j + 1) * 10}%")
        ax.set_xticks(range(len(seeds)), seeds)
    axs[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.17), ncol=3, frameon=False)
    axs[-1, 0].set_xlabel("Outer split seed")
    save(fig, folder, "Fig12_auxiliary_weights")


def plot_results(root: Path, records: dict):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "pdf.fonttype": 42})
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    if any(tag == "H" for tag, _, _ in records):
        example(folder, root / "tables" / "numerical_example")
    framework(folder)
    if ("H", "M", 42) in records:
        prototypes(root, folder)
    tasks = {}
    for code in NAMES:
        current = {(tag, seed): meta for (tag, c, seed), meta in records.items()
                   if c == code and series_of(seed) == "C"}
        seeds = sorted({s for _, s in current})
        if not seeds:
            continue
        if code == "M":
            estimate_plot(folder, code, current, seeds, local=True)
        else:
            regression_plot(folder, code, current, seeds)
        if ("V", seeds[0]) in current:
            tasks[code] = (current, seeds)
            estimate_plot(folder, code, current, seeds)
            if code != "M":
                joint = pd.read_csv(root / "tables" / "Table_XXII_joint_ridge.csv")
                intervals(folder, joint, code)
    if tasks:
        mixtures(folder, tasks)
