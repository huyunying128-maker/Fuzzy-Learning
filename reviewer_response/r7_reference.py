"""Reference-split switches, prediction traces and five stopping rules."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from core.r7_models import SWITCHES, local_path
from core.r7_partition import membership, partition
from core.r7_records import evaluate, make_record, observations, save_panel


STOP_RULES = [("HPD", t) for t in (1e-2, 1e-4, 1e-6, 1e-7)]
STOP_RULES += [(rule, 1e-6) for rule in ("DTD", "Harmonic", "SP", "Entropy")]


def prediction_trace(split, pred, weights, local, grades):
    y = split.y[split.test]
    cases = {"MaxAbsError": np.abs(pred - y).argmax(), "MinMaxWeight": weights.max(axis=1).argmin()}
    if split.code == "S":
        cases["Material8377"] = np.flatnonzero(split.test + 1 == 8377).item()
    rows = []
    for name, i in cases.items():
        groups = [[int(j + 1), grades[i, j], weights[i, j], local[i, j], weights[i, j] * local[i, j]]
                  for j in np.argsort(-weights[i])]
        rows.append([name, int(split.test[i] + 1), y[i], pred[i], groups])
    return rows


def run_reference(split, folder: Path):
    if split.seed != 42 or split.code == "M":
        raise ValueError("This comparison requires a regression split at seed 42.")
    meta = make_record(split, k=4, f=1.50, center=42, degree=1, penalty=1e-4, stops=[])
    data = observations(split)
    x, z = split.linear[split.train], split.linear[split.test]
    y = split.y[split.train]
    degrees = np.ones(x.shape[1], dtype=int)
    for rule, tol in STOP_RULES:
        start = perf_counter()
        part = partition(x, 4, 1.50, 42, rule, tol)
        h = membership(z, part.centers, 1.50)[0]
        args = (x, z, degrees, y, part.grades, h, 1.50)
        pred, weights, local = local_path(*args, "O8", [1e-4], penalize_bias=True, trace=True)
        elapsed = perf_counter() - start
        score = evaluate(meta, data, f"{rule}_{tol}", pred)
        log = dict(rule=rule, epsilon=tol, passes=len(part.history), pairs=part.history[-1][1],
                   trigger=part.trigger, seconds=elapsed, score=score, checks=part.history)
        if rule == "HPD" and tol == 1e-6:
            for name in SWITCHES:
                value = pred if name == "O8" else local_path(*args, name, [1e-4], penalize_bias=True)[0]
                evaluate(meta, data, name, value)
            log["trace"] = prediction_trace(split, pred, weights, local, h)
        meta["stops"].append(log)
    save_panel(folder, "H", meta, data)
