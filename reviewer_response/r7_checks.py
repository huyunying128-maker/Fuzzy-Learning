"""Check the local operators, row alignment, validation choices and paired outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.r7_models import local_design, local_path
from core.r7_partition import changed_pairs, membership, normalize, partition, rules
from core.r7_records import PENALTIES, select_penalty
from core.r7_transfer import design
from dataset.r7_data import SHAPES
from reviewer_response.r7_statistics import paired


def self_check():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 4))
    y = x[:, 0] - x[:, 2] * x[:, 3]
    degrees = np.array([1, 2, 3, 4])
    part = partition(x, 4, 1.5, 42)
    u = part.grades
    np.testing.assert_allclose(u.sum(1), 1)
    np.testing.assert_allclose(normalize(u, 1.5).sum(1), 1)
    zero = membership(x[:1], x[[0, 0, 1]], 1.5)[0]
    np.testing.assert_allclose(zero, [[0.5, 0.5, 0]])
    a, b = u.argmax(1), np.roll(u.argmax(1), 1)
    np.testing.assert_allclose(changed_pairs(a, b, 4) / (len(a) * (len(a) - 1)),
                               rules.hereditary_partition_distance(a, b))
    both = local_design(x, degrees, u[:, 0], "O8")
    np.testing.assert_allclose(both[:, :4], x)
    np.testing.assert_allclose(both[:, 4:], x * u[:, :1] ** degrees)
    expanded = design(x, {"PW": (u, u)}, "PW", 0)
    np.testing.assert_allclose(expanded[:, 8:].reshape(len(x), 4, 4).sum(1), x)
    args = (x[:48], x[48:], degrees, y[:48], u[:48], u[48:], 1.5)
    np.testing.assert_allclose(local_path(*args, "O0", [0.1]), local_path(*args, "O3", [0.1]))
    np.testing.assert_allclose(local_path(*args, "Duplicate", [0.2]),
                               local_path(*args, "O6", [0.1]), atol=1e-9)
    pred, weights, pieces = local_path(*args, "O8", [0.1], trace=True)
    np.testing.assert_allclose(pred, (weights * pieces).sum(1))
    hard = np.eye(4)[np.arange(60) % 4]
    hard_args = (*args[:4], hard[:48], hard[48:], 1.0)
    np.testing.assert_allclose(local_path(*hard_args, "O6", [0.1]),
                               local_path(*hard_args, "O7", [0.1]))
    labels = np.arange(60) % 10
    scores = local_path(x[:48], x[48:], degrees, np.eye(10)[labels[:48]],
                        u[:48], u[48:], 1.1, "O8", PENALTIES)
    record = {"grid": {}, "chosen": {}}
    select_penalty(record, "O8", PENALTIES, scores, labels[48:])
    np.testing.assert_equal(scores.shape, (7, 12, 10))
    np.testing.assert_equal(paired([3, 4, 5], [1, 4, 7], 80, 20)["wins"], 1)
    np.testing.assert_equal(paired([1, 2], [2, 3], 80, 20, higher=True)["wins"], 2)
    print("R7 self-check passed.")


def check_mixtures(code, batch):
    tree, mix = batch["Z"], batch["E"]
    suffix = "_prob" if code == "M" else ""
    base, second = tree["Raw" + suffix], tree["Raw2" + suffix]
    if code == "C":
        source, control = batch["Q"]["O8"], batch["Q"]["O6"]
    else:
        source, control = tree["PW" + suffix], tree["KM" + suffix]
    for model, side, w in (("PW", source, 0.2), ("PW10", source, 0.1), ("PW30", source, 0.3),
                           ("Raw2Mix", second, 0.2), ("ControlMix", control, 0.2)):
        pred = (1 - w) * base + w * side
        if code == "M":
            y = mix["observed"]
            np.testing.assert_array_equal(pred.argmax(1), mix[model + "_label"])
            np.testing.assert_allclose(-np.log(pred[np.arange(len(y)), y]), mix[model + "_nll"])
        else:
            np.testing.assert_allclose(pred, mix[model])


def audit(folder: Path, jobs):
    records = {}
    count = 0
    for job in jobs:
        code, seed = job["code"], job["seed"]
        batch = {}
        for tag in job["panels"]:
            key = f"{tag}_{code}_{seed}"
            meta = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
            if (meta["dataset"], meta["seed"]) != (code, seed):
                raise ValueError(f"Wrong dataset or seed in {key}")
            with np.load(folder / f"{key}.npz", allow_pickle=False) as source:
                arrays = dict(source)
            index, y = arrays["index1"], arrays["observed"]
            n = SHAPES[code][0]
            if len(index) != (n + 4) // 5 or index.min() < 1 or index.max() > n:
                raise ValueError(f"Incorrect outer split in {key}")
            np.testing.assert_equal(len(np.unique(index)), len(index))
            if batch:
                previous = next(iter(batch.values()))
                np.testing.assert_array_equal(previous["index1"], index)
                np.testing.assert_array_equal(previous["observed"], y)
            batch[tag] = arrays
            for model, values in meta["test"].items():
                if code == "M":
                    correct = int((arrays[model + "_label"] == y).sum())
                    result = [correct / len(y), arrays[model + "_nll"].mean(), correct]
                    if tag == "Z":
                        probabilities = arrays[model + "_prob"]
                        np.testing.assert_allclose(probabilities.sum(1), 1.0)
                        np.testing.assert_array_equal(probabilities.argmax(1), arrays[model + "_label"])
                        np.testing.assert_allclose(-np.log(probabilities[np.arange(len(y)), y]),
                                                   arrays[model + "_nll"])
                else:
                    error = arrays[model] - y
                    mse = np.mean(error ** 2)
                    result = [mse, np.mean(abs(error)), 1 - mse / y.var()]
                np.testing.assert_allclose(result, values, rtol=1e-10, atol=1e-11, err_msg=key + "/" + model)
                count += 1
            for name, grid in meta["grid"].items():
                choice = min(grid, key=lambda row: (row[-1], row[0]))
                np.testing.assert_allclose(choice, meta["chosen"][name])
            if tag == "H":
                np.testing.assert_allclose(meta["test"]["O0"], meta["test"]["O3"])
                for item in meta.get("stops", []):
                    for _, row, actual, prediction, parts in item.get("trace", []):
                        i = np.flatnonzero(index == row).item()
                        np.testing.assert_allclose([y[i], arrays["O8"][i]], [actual, prediction])
                        np.testing.assert_allclose(sum(p[4] for p in parts), prediction)
            records[tag, code, seed] = meta
        if "E" in batch:
            check_mixtures(code, batch)
    print(f"Checked {len(records)} panels and {count} score rows.")
    return records
