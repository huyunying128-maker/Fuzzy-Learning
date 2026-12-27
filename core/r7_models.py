"""Local polynomial blocks and ridge paths for regression and multiclass scores."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.linalg import eigh

from core.r7_partition import normalize


SWITCHES = {
    "O0": (0, 0, 0), "O1": (1, 0, 0), "O2": (0, 1, 0), "O3": (0, 0, 1),
    "O4": (1, 1, 0), "O5": (1, 0, 1), "O6": (0, 1, 1), "O7": (1, 1, 1),
    "O8": (2, 1, 1),
}


def screened_basis(split):
    x, fit = split.x, split.fit
    degree = 2 if split.code == "C" else 4
    selected = np.arange(32 if split.code == "M" else x.shape[1])
    if split.code == "S":
        corr = np.abs(np.corrcoef(x[fit].T, split.y[fit])[-1, :-1])
        selected = np.argsort(-corr, kind="stable")[:12]
    v = x[:, selected]
    train = v[fit]
    width = v.shape[1]
    pairs = list(combinations(range(width), 2))
    pairs.sort(key=lambda ij: (-np.var(train[:, ij[0]] * train[:, ij[1]]), ij))
    pairs = pairs[:width]
    columns = [v ** r for r in range(1, degree + 1)]
    columns.extend(v[:, i] * v[:, j] for i, j in pairs)
    degrees = np.r_[np.repeat(np.arange(1, degree + 1), width), np.full(width, 2)]
    details = dict(degree=degree, coordinates=selected.tolist(), products=pairs, terms=len(degrees) + 1)
    return np.column_stack(columns), degrees, details


def local_design(basis, degrees, grades, model):
    if model == "Duplicate":
        return np.column_stack((basis, basis))
    if model in ("FixedI", "Uniform"):
        return basis * (0.1 ** degrees)
    mode = 2 if model == "KM8" else SWITCHES.get(model, (0, 1, 1))[0]
    if mode == 0:
        return basis
    scaled = basis * (grades[:, None] ** degrees)
    return scaled if mode == 1 else np.column_stack((basis, scaled))


def ridge_path(x, z, y, penalties, weights=None, penalize_bias=False):
    """Weighted centering leaves the intercept free in screened and joint fits."""
    if penalize_bias:
        x = np.column_stack((np.ones(len(x)), x))
        z = np.column_stack((np.ones(len(z)), z))
        offset = 0.0
    else:
        mean = np.average(x, axis=0, weights=weights)
        offset = np.average(y, axis=0, weights=weights)
        x, z, y = x - mean, z - mean, y - offset
    xt = x.T if weights is None else x.T * weights
    gram, rhs = xt @ x, xt @ y
    if len(penalties) == 1:
        gram.flat[::len(gram) + 1] += penalties[0]
        return [z @ np.linalg.solve(gram, rhs) + offset]
    values, vectors = eigh(gram, overwrite_a=True)
    values = np.maximum(values, 0.0)
    projection = vectors.T @ rhs
    if y.ndim == 2:
        values = values[:, None]
        return [z @ (vectors @ (projection / (values + alpha))) + offset for alpha in penalties]
    coefficients = projection[:, None] / (values[:, None] + np.asarray(penalties)[None, :])
    prediction = z @ (vectors @ coefficients) if penalize_bias else (z @ vectors) @ coefficients
    return list((prediction + offset).T)


def local_path(x, z, degrees, y, u, h, f, model, penalties, *, penalize_bias=False, trace=False):
    """Keep the same fitted partition when toggling input, fit and aggregation."""
    if model not in SWITCHES and model not in ("Hard", "FixedI", "Uniform", "Duplicate", "KM8"):
        raise ValueError(f"Unknown local model {model}")
    _, weighted, aggregate = SWITCHES.get(model, (0, 1, 1))
    if model == "Uniform":
        u, h = np.full((len(x), 1), 0.1), np.full((len(z), 1), 0.1)
    if model == "Duplicate" and y.ndim == 2:
        # Two identical slope blocks are equivalent to a single block with half the penalty.
        model, penalties = "O6", [a / 2 for a in penalties]
    if model in ("O0", "O3"):
        return ridge_path(x, z, y, penalties, penalize_bias=penalize_bias)
    firing = normalize(h, f) if aggregate else np.eye(h.shape[1])[h.argmax(axis=1)]
    predictions = np.zeros((len(penalties), len(z)) + y.shape[1:])
    pieces = []
    for j in range(u.shape[1]):
        weights = u[:, j] ** f if weighted else np.ones(len(x))
        if weights.sum() <= 1e-12:
            if np.any(firing[:, j] > 1e-12):
                raise ValueError("A test case activated an empty group.")
            continue
        train = local_design(x, degrees, u[:, j], model)
        test = local_design(z, degrees, h[:, j], model)
        values = ridge_path(train, test, y, penalties, weights, penalize_bias)
        weight = firing[:, j] if y.ndim == 1 else firing[:, j, None]
        for i, value in enumerate(values):
            predictions[i] += weight * value
        if trace:
            pieces.append(values[0])
    if trace:
        return predictions[0], firing, np.stack(pieces, axis=1)
    return predictions
