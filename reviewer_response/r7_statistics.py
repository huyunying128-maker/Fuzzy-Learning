"""Pair by split seed before calculating gains and the overlap sensitivity interval."""

from __future__ import annotations

import numpy as np
from scipy.stats import t

from core.r7_records import GROUPS, SERIES
from regression.r7_regression import select_groups


def paired(reference, model, n_train, n_test, higher=False):
    reference, model = np.asarray(reference, float), np.asarray(model, float)
    if reference.shape != model.shape or not len(model):
        raise ValueError("Expected a nonempty pair of aligned score vectors.")
    difference = model - reference if higher else reference - model
    n = len(model)
    mean = float(difference.mean())
    row = dict(splits=n, reference_mean=reference.mean(), model_mean=model.mean(), gain=mean,
               wins=int((difference > 0).sum()), losses=int((difference < 0).sum()),
               ties=int((difference == 0).sum()))
    if n > 1:
        sd = difference.std(ddof=1)
        critical = t.ppf(0.975, n - 1)
        width = critical * sd / np.sqrt(n)
        overlap = critical * sd * np.sqrt(1 / n + n_test / n_train)
        p_value = 2 * t.sf(abs(mean) * np.sqrt(n) / sd, n - 1) if sd else float(mean == 0)
        row.update(reference_sd=reference.std(ddof=1), model_sd=model.std(ddof=1), gain_sd=sd,
                   lower=mean - width, upper=mean + width, overlap_lower=mean - overlap,
                   overlap_upper=mean + overlap, paired_p=p_value)
    return row


def series_of(seed):
    return next(name for name, seeds in SERIES.items() if seed in seeds)


def panel_scores(records, panel):
    return {s: record["test"] for (tag, s), record in records.items() if tag == panel}


def select_first_order(records):
    scores, log = {}, []
    for seed in sorted(s for tag, s in records if tag == "A4"):
        fits = {k: records[f"A{k}", seed] for k in GROUPS}
        for rule in ("Val", "XB", "Grid"):
            row = scores.setdefault(rule, {}).setdefault(seed, {})
            for model in ("O6", "O7", "O8"):
                k = select_groups(fits, rule, model)
                name = model + "_tuned" if rule == "Grid" else model
                fit = fits[k]
                row[model] = fit["test"][name]
                penalty = fit["chosen"][model][0] if rule == "Grid" else 1e-4
                log.append(dict(seed=seed, rule=rule, model=model, k=k, penalty=penalty,
                                mse=row[model][0], mae=row[model][1]))
    return scores, log


def comparisons(panel):
    if panel in ("A4", "A8", "A16", "Val", "XB", "Grid"):
        pairs = [("O6", "O7"), ("O6", "O8"), ("O7", "O8")]
        if panel.startswith("A"):
            pairs.extend([("Duplicate", "O8"), ("O6_tuned", "O8_tuned")])
        return pairs
    if panel == "Q":
        return [(ref, "O8") for ref in ("O0", "Hard", "O6", "O7", "Duplicate")] + [
            ("O6", "O7"), ("O6", "O8_at_O6")]
    if panel == "N":
        return [(ref, "O8") for ref in ("O6", "O7", "Duplicate", "FixedI", "Uniform", "KM8")] + [
            ("O6", "O7")]
    if panel == "V":
        return [(ref, "PW") for ref in ("Raw", "Grades", "Hard", "KM")]
    if panel == "Z":
        return [("Raw", "PW"), ("KM", "PW")]
    if panel == "E":
        return [(ref, "PW") for ref in ("Raw", "Raw2Mix", "ControlMix")] + [
            ("Raw", "PW10"), ("Raw", "PW30")]
    return []


def paired_rows(code, panel, data, n_train, n_test):
    seeds = sorted(data)
    metrics = ("accuracy_pct", "ce") if code == "M" else ("mse", "mae")
    for reference, model in comparisons(panel):
        for index, metric in enumerate(metrics):
            higher = metric == "accuracy_pct"
            factor = 100.0 if higher else 1.0
            first = [data[s][reference][index] * factor for s in seeds]
            second = [data[s][model][index] * factor for s in seeds]
            result = paired(first, second, n_train, n_test, higher)
            yield dict(panel=panel, reference=reference, model=model, metric=metric, **result)
