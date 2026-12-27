"""Joint ridge, compact XGBoost and matched prediction averages for Tables XXI and XXII."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np

from core.r7_models import ridge_path
from core.r7_partition import grade_views
from core.r7_records import PENALTIES, evaluate, make_record, observations, save_panel, select_penalty


features = import_module("core.11_partition_feature_layer")
TREE_SETTINGS = {"C": (600, 4, 256), "S": (700, 6, 256), "M": (50, 4, 64)}
RIDGE_VIEWS = ("Raw", "Grades", "Hard", "KM", "PW")


def design(x, views, name, side, compact=False):
    if name in ("Raw", "Raw2"):
        return x
    return features.build_partition_feature_layer(
        x, views[name][side], include_gated=(not compact and name != "Grades")
    )


def joint_ridge(split, folder, k, f, preprocessing):
    start = perf_counter()
    meta = make_record(split, k=k, f=f, center=split.center_seed, widths={}, fit_times={})
    data = observations(split)
    penalties = PENALTIES[2:] if split.code == "C" else PENALTIES
    for stage, train, test in split.stages():
        views, log = grade_views(split.x, train, test, k, f, split.center_seed)
        meta["part"][stage] = log
        y = split.y[train]
        if split.code == "M":
            y = np.eye(10)[y]
        for name in RIDGE_VIEWS:
            tick = perf_counter()
            x = design(split.x[train], views, name, 0)
            z = design(split.x[test], views, name, 1)
            meta["widths"][name] = x.shape[1]
            grid = penalties if stage == "validation" else [meta["chosen"][name][0]]
            path = ridge_path(x, z, y, grid)
            if stage == "validation":
                select_penalty(meta, name, grid, path, split.y[test])
            else:
                evaluate(meta, data, name, path[0])
            del x, z, path
            meta["fit_times"][stage + "_" + name] = perf_counter() - tick
    meta["preprocessing_seconds"] = preprocessing
    meta["seconds"] = perf_counter() - start + preprocessing
    save_panel(folder, "V", meta, data)
    return views, log


def boosted_trees(split, folder, k, f, views, log):
    import xgboost as xgb

    rounds, depth, bins = TREE_SETTINGS[split.code]
    meta = make_record(split, k=k, f=f, center=split.center_seed, widths={}, tree_seconds={},
                       rounds=rounds, depth=depth, bins=bins)
    meta["part"] = log
    data = observations(split)
    x, z = split.x[split.train], split.x[split.test]
    for name in ("Raw", "Raw2", "KM", "PW"):
        start = perf_counter()
        train = design(x, views, name, 0, compact=True)
        test = design(z, views, name, 1, compact=True)
        meta["widths"][name] = train.shape[1]
        params = dict(nthread=1, max_depth=depth, max_bin=bins, tree_method="hist", eta=0.05,
                      seed=split.seed + (10000 if name == "Raw2" else 0), subsample=0.9,
                      colsample_bytree=0.9, objective="reg:squarederror")
        if split.code == "M":
            params.update(objective="multi:softprob", num_class=10)
        dtrain = xgb.DMatrix(train, label=split.y[split.train], nthread=1)
        model = xgb.train(params, dtrain, num_boost_round=rounds, verbose_eval=False)
        margins = model.predict(xgb.DMatrix(test, nthread=1), output_margin=True).astype(float)
        evaluate(meta, data, name, margins, save_proba=True)
        meta["tree_seconds"][name] = perf_counter() - start
        del dtrain, model
    save_panel(folder, "Z", meta, data)
    return data


def mix_predictions(split, folder, trees):
    """Mix outputs on aligned test rows, using class probabilities for MNIST."""
    classification = split.code == "M"
    suffix = "_prob" if classification else ""
    base, second = trees["Raw" + suffix], trees["Raw2" + suffix]
    if split.code == "C":
        with np.load(folder / f"Q_C_{split.seed}.npz", allow_pickle=False) as local:
            for key in ("index1", "observed"):
                np.testing.assert_array_equal(trees[key], local[key])
            auxiliary, control = local["O8"], local["O6"]
    else:
        auxiliary, control = trees["PW" + suffix], trees["KM" + suffix]
    meta = make_record(split, weight=0.2, side="Q O8" if split.code == "C" else "Z PW",
                       control="Q O6" if split.code == "C" else "Z KM")
    data = observations(split)
    recipes = [("Raw", base, 0.0), ("Raw2Mix", second, 0.2), ("ControlMix", control, 0.2),
               ("PW10", auxiliary, 0.1), ("PW", auxiliary, 0.2), ("PW30", auxiliary, 0.3)]
    for name, side, weight in recipes:
        pred = (1.0 - weight) * base + weight * side
        evaluate(meta, data, name, pred, probabilities=classification)
    save_panel(folder, "E", meta, data)


def run_transfer(split, folder: Path, preprocessing=0.0):
    k, f = (10, 1.10) if split.code == "M" else (16, 1.50)
    views, log = joint_ridge(split, folder, k, f, preprocessing)
    trees = boosted_trees(split, folder, k, f, views, log)
    mix_predictions(split, folder, trees)
