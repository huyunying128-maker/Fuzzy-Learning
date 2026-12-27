"""Record validation decisions, test metrics and one-based source rows for each panel."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


metrics = import_module("core.02_metrics")
PENALTIES = (0.0001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
GROUPS = (4, 8, 16)
SERIES = {"R": (42,), "B": tuple(range(111, 202, 10)), "C": tuple(range(211, 302, 10))}


def make_record(split, **settings):
    return dict(dataset=split.code, seed=split.seed, p=2, grid={}, chosen={}, part={}, test={}, **settings)


def observations(split):
    return dict(index1=split.test + 1, observed=split.y[split.test])


def select_penalty(record, model, grid, predictions, y):
    options = []
    for penalty, prediction in zip(grid, predictions):
        if prediction.ndim == 1:
            options.append([penalty, float(np.mean((prediction - y) ** 2))])
        else:
            def objective(tau):
                lp = log_softmax(tau * prediction, axis=1)
                return float(-lp[np.arange(len(y)), y].mean())

            optimum = minimize_scalar(objective, bounds=(0.01, 100.0), method="bounded",
                                      options={"xatol": 1e-7})
            if not optimum.success:
                raise RuntimeError(f"Calibration failed for {model}.")
            options.append([penalty, float(optimum.x), float(optimum.fun)])
    record["grid"][model] = options
    record["chosen"][model] = min(options, key=lambda row: (row[-1], row[0]))


def evaluate(record, arrays, model, prediction, *, probabilities=False, save_proba=False):
    y = arrays["observed"]
    if prediction.ndim == 1:
        scores = metrics.regression_metrics(y, prediction)
        arrays[model] = prediction
        result = [scores[k] for k in ("mse", "mae", "r2")]
    else:
        if probabilities:
            np.testing.assert_allclose(prediction.sum(axis=1), 1.0, atol=1e-10)
            lp = np.log(prediction)
        else:
            tau = record["chosen"][model][1] if model in record["chosen"] else 1.0
            lp = log_softmax(prediction * tau, axis=1)
        label = lp.argmax(axis=1).astype(np.uint8)
        loss = -lp[np.arange(len(y)), y]
        arrays[model + "_label"] = label
        arrays[model + "_nll"] = loss
        if save_proba:
            arrays[model + "_prob"] = np.exp(lp)
        correct = int((label == y).sum())
        result = [correct / len(y), float(loss.mean()), correct]
    record["test"][model] = result
    return result


def save_panel(folder: Path, panel: str, record: dict, arrays: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    key = f"{panel}_{record['dataset']}_{record['seed']}"
    metadata = json.dumps(record, indent=2, allow_nan=False)
    temp = folder / f"{key}.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(folder / f"{key}.npz")
    (folder / f"{key}.json").write_text(metadata, encoding="utf-8")
    print(f"Saved {key}", flush=True)
