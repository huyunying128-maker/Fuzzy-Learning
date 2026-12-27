"""Matched first-order TS controls and screened polynomial models for R7."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.r7_models import local_path, screened_basis
from core.r7_partition import membership, partition
from core.r7_records import GROUPS, PENALTIES, evaluate, make_record, observations, save_panel, select_penalty


def first_order(split, k: int, folder: Path):
    x, f = split.linear, 1.50
    degrees = np.ones(x.shape[1], dtype=int)
    meta = make_record(split, k=k, f=f, center=split.seed, degree=1, terms=1 + x.shape[1], penalty=1e-4)
    data = observations(split)
    for stage, train, test in split.stages():
        part = partition(x[train], k, f, split.seed)
        h = membership(x[test], part.centers, f)[0]
        meta["part"][stage] = part.summary()
        if stage == "validation":
            meta["XB"] = part.xie_beni(x[train])
        for model in ("O6", "O7", "O8", "Duplicate"):
            grid = PENALTIES if stage == "validation" else [1e-4, meta["chosen"][model][0]]
            values = local_path(x[train], x[test], degrees, split.y[train], part.grades, h, f,
                                model, grid, penalize_bias=True)
            if stage == "validation":
                select_penalty(meta, model, grid, values, split.y[test])
            else:
                evaluate(meta, data, model, values[0])
                evaluate(meta, data, model + "_tuned", values[1])
    save_panel(folder, f"A{k}", meta, data)
    return meta


def screened_regression(split, folder):
    k = 8 if split.code == "C" else 16
    basis, degrees, info = screened_basis(split)
    meta = make_record(split, k=k, f=1.50, center=split.center_seed, **info)
    data = observations(split)
    for stage, train, test in split.stages():
        x, z, y = basis[train], basis[test], split.y[train]
        for exponent, models in ((1.0, ("O0", "Hard")), (1.5, ("O6", "O7", "O8", "Duplicate"))):
            part = partition(split.x[train], k, exponent, split.center_seed)
            h = membership(split.x[test], part.centers, exponent)[0]
            meta["part"][stage + ("_hard" if exponent == 1 else "_fuzzy")] = part.summary()
            for model in models:
                grid = PENALTIES if stage == "validation" else [meta["chosen"][model][0]]
                values = local_path(x, z, degrees, y, part.grades, h, exponent, model, grid)
                if stage == "validation":
                    select_penalty(meta, model, grid, values, split.y[test])
                else:
                    evaluate(meta, data, model, values[0])
                    if model in ("O7", "O8"):
                        penalty = meta["chosen"]["O6"][0]
                        fixed = local_path(x, z, degrees, y, part.grades, h, exponent, model, [penalty])
                        evaluate(meta, data, model + "_at_O6", fixed[0])
    save_panel(folder, "Q", meta, data)


def select_groups(fits, rule, model):
    def rank(k):
        record = fits[k]
        if rule == "XB":
            value = record["XB"] if record["XB"] is not None else np.inf
        elif rule == "Val":
            value = record["grid"][model][0][-1]
        elif rule == "Grid":
            value = record["chosen"][model][-1]
        else:
            raise ValueError(rule)
        return value, k

    return min(GROUPS, key=rank)


def run_regression(split, folder: Path):
    for k in GROUPS:
        first_order(split, k, folder)
    screened_regression(split, folder)
