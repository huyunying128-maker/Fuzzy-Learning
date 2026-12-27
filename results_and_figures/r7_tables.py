"""Build manuscript tables from the current run and keep the three split series separate."""

from __future__ import annotations

from collections import defaultdict
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from core.r7_models import SWITCHES
from core.r7_records import GROUPS
from dataset.r7_data import NAMES, SHAPES
from reviewer_response.r7_statistics import paired_rows, panel_scores, select_first_order, series_of


LOCAL_TABLE = {"C": "XI_concrete", "S": "XIII_superconductivity", "M": "XV_mnist"}
EXTERNAL_TABLE = {"C": "XII_concrete_external", "S": "XIV_superconductivity_external",
                  "M": "XVI_mnist_external"}


def sd(x):
    return np.std(x, ddof=1) if len(x) > 1 else None


def metric_row(code, scores):
    if code == "M":
        return dict(accuracy_pct=100 * scores[0], ce=scores[1], correct=scores[2])
    return dict(mse=scores[0], mae=scores[1], r2=scores[2])


def summarize(code, data, model):
    a = np.array([test[model] for test in data.values()])
    if code == "M":
        return dict(accuracy_pct=100 * a[:, 0].mean(), accuracy_sd=sd(100 * a[:, 0]),
                    ce=a[:, 1].mean(), ce_sd=sd(a[:, 1]), correct=int(a[:, 2].sum()),
                    decisions=len(a) * (SHAPES[code][0] // 5))
    return dict(mse=a[:, 0].mean(), mse_sd=sd(a[:, 0]), median_mse=np.median(a[:, 0]),
                mae=a[:, 1].mean(), r2=a[:, 2].mean())


def reference_tables(out, code, meta):
    for model, flags in SWITCHES.items():
        scores = meta["test"][model]
        measured = metric_row(code, scores)
        if code == "M":
            measured["accuracy_fraction"] = scores[0]
        out["XVII_ablation"].append(dict(dataset=NAMES[code], seed=42, model=model,
                                         input_block="Both" if model == "O8" else str(flags[0]),
                                         weighted_fit=flags[1], aggregate=flags[2], **measured))
    for stop in meta.get("stops", []):
        base = dict(dataset=NAMES[code], rule=stop["rule"], tolerance=stop["epsilon"])
        out["XIX_stopping"].append(dict(**base, passes=stop["passes"], changed_pairs=stop["pairs"],
                                        seconds=stop["seconds"], trigger=stop["trigger"],
                                        **metric_row(code, stop["score"])))
        for step, count, statistic, change in stop["checks"]:
            out["stopping_history"].append(dict(**base, step=step, changed_pairs=count,
                                                 statistic=statistic, displacement=change))
        for name, row, y, pred, parts in stop.get("trace", []):
            for j, grade, weight, estimate, contribution in parts:
                out["IX_trace"].append(dict(dataset=NAMES[code], case=name, source_row=row,
                                            observed=y, prediction=pred, group=j, membership=grade,
                                            weight=weight, local_estimate=estimate, contribution=contribution))


def add_records(out, all_records):
    for (tag, code, seed), meta in sorted(all_records.items()):
        base = dict(series=series_of(seed), dataset=NAMES[code], panel=tag, seed=seed)
        config = {name: meta.get(name) for name in ("degree", "k", "p", "f", "center",
                                                    "penalty", "multiplier", "rounds", "depth", "bins",
                                                    "weight", "side", "control")}
        if meta["grid"]:
            grid = next(iter(meta["grid"].values()))
            config["penalty_grid"] = ", ".join(str(row[0]) for row in grid)
            config["selection_loss"] = "CE" if code == "M" else "MSE"
        if tag != "E":
            config.update(stopping="HPD", tolerance=1e-6, max_iter=300)
        out["VIII_settings"].append(dict(**base, **config))
        if tag == "H":
            reference_tables(out, code, meta)
        if "XB" in meta:
            out["xie_beni"].append(dict(**base, k=meta["k"], xb=meta["XB"] if meta["XB"] is not None else np.inf))
        for model, score in meta["test"].items():
            out["split_metrics"].append(dict(**base, model=model, **metric_row(code, score)))
        for model, options in meta["grid"].items():
            for option in options:
                out["validation_grid"].append(dict(**base, model=model, penalty=option[0],
                                                    multiplier=option[1] if code == "M" else None,
                                                    loss=option[-1], selected=int(option == meta["chosen"][model])))
        if "seconds" in meta:
            out["timing"].append(dict(**base, model="all_views", seconds=meta["seconds"],
                                      preprocessing_seconds=meta.get("preprocessing_seconds")))
        for name, seconds in meta.get("tree_seconds", {}).items():
            out["timing"].append(dict(**base, model=name, seconds=seconds))


def repeated_tables(out, code, series, records):
    base = dict(series=series, dataset=NAMES[code])
    n = SHAPES[code][0]
    n_test = (n + 4) // 5
    tags = ["N"] if code == "M" else ["A4", "A8", "A16", "Q"]
    selected, selection = select_first_order(records)
    for row in selection:
        out["selection"].append(dict(**base, **row))
    for panel in tags + list(selected) + ["V", "Z", "E"]:
        data = selected[panel] if panel in selected else panel_scores(records, panel)
        if not data:
            continue
        samples = len(data)
        meta = records[panel, min(data)] if panel not in selected else {}
        wins = {}
        for result in paired_rows(code, panel, data, n - n_test, n_test):
            row = dict(**base, **result)
            out["paired_statistics"].append(row)
            if result["metric"] not in ("mse", "accuracy_pct"):
                continue
            ref, model = result["reference"], result["model"]
            wins[ref, model] = row["wins"]
            if panel == "V":
                out["XXII_joint_ridge"].append(row)
            if model == "O8" and (ref == "O6" and panel in tags or ref == "O7" and panel in ("Q", "N")):
                out["XVIII_local_pairs"].append(row)
            if panel == "E":
                out["mixture_comparisons"].append(row)
            for seed, test in sorted(data.items()):
                a, b = test[ref][0], test[model][0]
                delta = (b - a) * 100 if code == "M" else a - b
                out["paired_gains"].append(dict(**base, panel=panel, seed=seed, reference=ref,
                                                model=model, metric=result["metric"], gain=delta))
        if panel in ("Q", "N"):
            for model in next(iter(data.values())):
                width = meta["terms"]
                if model in ("O8", "O8_at_O6", "KM8", "Duplicate"):
                    width = 2 * width - 1
                out[LOCAL_TABLE[code]].append(dict(**base, model=model, terms=width, splits=samples,
                                                   **summarize(code, data, model)))
        elif panel in ("V", "Z"):
            for model in ("Raw", "KM", "PW"):
                out[EXTERNAL_TABLE[code]].append(dict(**base, learner="Joint ridge" if panel == "V" else "XGBoost",
                                                       model=model, width=meta["widths"][model], splits=samples,
                                                       **summarize(code, data, model)))
        elif panel == "E":
            tree = records["Z", min(data)]
            row = dict(**base, splits=samples, rounds=tree["rounds"], depth=tree["depth"], bins=tree["bins"],
                       auxiliary=meta["side"], weight=meta["weight"])
            for name, sample, model in (("raw", data, "Raw"), ("compact", panel_scores(records, "Z"), "PW"),
                                        ("mix", data, "PW")):
                scores = summarize(code, sample, model)
                key = "accuracy_pct" if code == "M" else "mse"
                row[name] = scores[key]
                row[name + "_sd"] = scores["accuracy_sd" if code == "M" else "mse_sd"]
            compact = panel_scores(records, "Z")
            sign = 1 if code == "M" else -1
            row.update(metric=key, compact_wins=sum(sign * (v["PW"][0] - v["Raw"][0]) > 0
                                                      for v in compact.values()), mix_wins=wins["Raw", "PW"],
                       vs_two_raw=wins["Raw2Mix", "PW"], vs_control=wins["ControlMix", "PW"])
            out["XXI_xgboost"].append(row)
        else:
            row = dict(**base, setting=panel, splits=samples)
            for model in ("O6", "O7", "O8"):
                score = summarize(code, data, model)
                for field in ("mse", "mse_sd", "mae"):
                    row[model + "_" + field] = score[field]
                if panel in selected:
                    for k in GROUPS:
                        row[f"{model}_k{k}"] = sum(item["rule"] == panel and item["model"] == model
                                                     and item["k"] == k for item in selection)
            row.update(wins_vs_O6=wins["O6", "O8"], wins_vs_O7=wins["O7", "O8"])
            out["XX_first_order"].append(row)


def export_tables(root: Path, records: dict):
    folder = root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    out = defaultdict(list)
    add_records(out, records)
    for code, name in NAMES.items():
        if not any(c == code for _, c, _ in records):
            continue
        n, d = SHAPES[code]
        test = (n + 4) // 5
        train = n - test
        valid = (train + 4) // 5
        task = "classification" if code == "M" else "regression"
        out["VII_datasets"].append(dict(dataset=name, task=task, features=d, outer_train=train, outer_test=test,
                                         inner_fit=train - valid, validation=valid))
        for series in ("B", "C"):
            subset = {(tag, seed): meta for (tag, c, seed), meta in records.items()
                      if c == code and series_of(seed) == series}
            if not subset:
                continue
            repeated_tables(out, code, series, subset)
            first = min(s for _, s in subset)
            local = subset[("N" if code == "M" else "Q"), first]["terms"]
            full = subset.get(("V", first), {}).get("widths", {})
            out["X_widths"].append(dict(dataset=name, series=series, first_order=None if code == "M" else d + 1,
                                         first_order_both=None if code == "M" else 2 * d + 1,
                                         screened=local, screened_both=2 * local - 1, raw=full.get("Raw"),
                                         compact=full.get("Grades"), full=full.get("PW"),
                                         full_mib=train * full["PW"] * 8 / 2**20 if full else None))
    if ("H", "M", 42) in records:
        with np.load(root / "records" / "digit_prototypes.npz", allow_pickle=False) as digits:
            for j in range(10):
                out["digit_centroids"].append(dict(source_row=int(digits["index1"]), digit=j,
                                                    **{k: digits[k][j] for k in ("counts", "distances", "grades", "weights")}))
    for key, rows in out.items():
        frame = pd.DataFrame(rows)
        if key[0].isupper() and "series" in frame and key != "VIII_settings":
            for group, part in frame.groupby("series"):
                target = folder / "series_B" if group == "B" else folder
                target.mkdir(exist_ok=True)
                part.to_csv(target / f"Table_{key}.csv", index=False)
        else:
            prefix = "Table_" if key[0].isupper() else ""
            frame.to_csv(folder / f"{prefix}{key}.csv", index=False)
    if "timing" in out:
        frame = pd.DataFrame(out["timing"])
        frame.groupby(["series", "dataset", "panel", "model"])["seconds"].agg(["mean", "std", "count"]).to_csv(
            folder / "timing_summary.csv")
    if any(tag == "H" for tag, _, _ in records):
        example = folder / "numerical_example"
        import_module("appendix_examples.01_appendix_points_and_centroids").export_appendix_inputs(example)
        import_module("appendix_examples.02_crisp_clustering_example").run_crisp_appendix_example(example)
        import_module("appendix_examples.03_fuzzy_clustering_example").run_fuzzy_appendix_example(example)
