"""Euclidean hard and fuzzy partitions with a separate displacement safeguard."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

import numpy as np
from scipy.spatial.distance import cdist, pdist


rules = import_module("core.05_truncation_rules")
EPSILON = 1e-12


def membership(x: np.ndarray, centers: np.ndarray, f: float) -> tuple:
    distance = cdist(x, centers, "euclidean")
    if f <= 1.0 + EPSILON:
        return np.eye(len(centers))[distance.argmin(axis=1)], distance
    zero = distance <= EPSILON
    scores = np.maximum(distance, EPSILON) ** (-2.0 / (f - 1.0))
    rows = zero.any(axis=1)
    scores[rows] = zero[rows]
    return scores / scores.sum(axis=1, keepdims=True), distance


def normalize(grades: np.ndarray, f: float) -> np.ndarray:
    weights = grades ** f
    return weights / weights.sum(axis=1, keepdims=True)


def changed_pairs(previous: np.ndarray, current: np.ndarray, k: int) -> int:
    table = np.bincount(previous * k + current, minlength=k * k).reshape(k, k)

    def pairs(counts):
        counts = counts.astype(np.int64, copy=False)
        return int((counts * (counts - 1)).sum() // 2)

    return pairs(table.sum(0)) + pairs(table.sum(1)) - 2 * pairs(table)


def entropy(u, f):
    values = u.mean(axis=0) if f == 1 else u
    positive = values[values > 0]
    return -(positive @ np.log(positive)) / (1 if f == 1 else len(u))


@dataclass
class Partition:
    centers: np.ndarray
    grades: np.ndarray
    trigger: str
    history: list

    def summary(self):
        return [len(self.history), self.trigger, self.history[-1][1]]

    def xie_beni(self, x):
        separation = pdist(self.centers).min()
        if separation <= 0:
            return None
        residual = cdist(x, self.centers) * self.grades
        return float((residual ** 2).sum() / len(x) / separation ** 2)


def partition(x, k, f, seed, rule="HPD", tolerance=1e-6, max_iter=300) -> Partition:
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=k, replace=False)].copy()
    history = []
    trigger = "limit"
    previous = None
    for step in range(1, max_iter + 1):
        u, distances = membership(x, centers, f)
        labels = u.argmax(axis=1)
        count = statistic = None
        state = rules.TruncationState(distances, u, labels)
        if previous is not None:
            count = changed_pairs(previous.labels, labels, k)
            if rule == "HPD":
                statistic = count / (len(x) * (len(x) - 1)) if len(x) > 1 else 0.0
            elif rule == "Entropy":
                statistic = abs(entropy(u, f) - entropy(previous.membership, f))
            else:
                statistic = rules.truncation_value(rule, state, previous)
        history.append([step, count, float(statistic) if statistic is not None else None, None])
        if statistic is not None and statistic <= tolerance:
            trigger = rule
            break
        weights = u ** f
        mass = weights.sum(axis=0)
        active = mass > EPSILON
        updated = centers.copy()
        updated[active] = (weights.T @ x)[active] / mass[active, None]
        change = float(np.abs(updated - centers).max())
        history[-1][-1] = change
        centers = updated
        if change <= 1e-6:
            trigger = "displacement"
            break
        previous = state
    return Partition(centers, membership(x, centers, f)[0], trigger, history)


def grade_views(x, train, test, k, f, seed):
    """KM uses soft grades at the same centers used by Hard."""
    views, summaries = {}, {}
    for name, exponent in (("Hard", 1.0), ("PW", f)):
        fit = partition(x[train], k, exponent, seed)
        views[name] = (fit.grades, membership(x[test], fit.centers, exponent)[0])
        summaries[name] = fit.summary()
        if name == "Hard":
            views["KM"] = tuple(membership(x[rows], fit.centers, f)[0] for rows in (train, test))
    views["Grades"] = views["PW"]
    return views, summaries
