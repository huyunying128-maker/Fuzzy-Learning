"""Local ten-output ridge classification and a separate pixel-space prototype example."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from core.r7_models import SWITCHES, local_path, screened_basis
from core.r7_partition import grade_views, membership, normalize
from core.r7_records import PENALTIES, evaluate, make_record, observations, save_panel, select_penalty


MODELS = ("O6", "O7", "FixedI", "Uniform", "Duplicate", "KM8", "O8")


def save_prototypes(split, pixels: np.ndarray, folder: Path):
    row = split.test[split.y[split.test] == 4][0]
    labels = split.y[split.train]
    means = np.stack([(pixels[split.train[labels == j]].astype(float) / 255).mean(axis=0)
                      for j in range(10)])
    image = pixels[[row]].astype(float) / 255
    u, distances = membership(image, means, 1.10)
    weights = normalize(u, 1.10)
    images = np.vstack((image, weights @ means, means)).reshape(12, 28, 28)
    np.savez_compressed(folder / "digit_prototypes.npz", index1=row + 1, counts=np.bincount(labels),
                        images=images, grades=u[0], weights=weights[0], distances=distances[0])


def run_mnist(split, folder: Path, pixels, preprocessing=0.0):
    start = time.perf_counter()
    k, f = 10, 1.10
    basis, degrees, info = screened_basis(split)
    meta = make_record(split, k=k, f=f, center=split.center_seed, **info)
    data = observations(split)
    for stage, train, test in split.stages():
        views, log = grade_views(split.x, train, test, k, f, split.center_seed)
        meta["part"][stage] = log
        labels = np.eye(10)[split.y[train]]
        x, z = basis[train], basis[test]
        for model in MODELS:
            u, h = views["KM" if model == "KM8" else "PW"]
            grid = PENALTIES if stage == "validation" else [meta["chosen"][model][0]]
            scores = local_path(x, z, degrees, labels, u, h, f, model, grid)
            if stage == "validation":
                select_penalty(meta, model, grid, scores, split.y[test])
            else:
                evaluate(meta, data, model, scores[0])
    meta["preprocessing_seconds"] = preprocessing
    meta["seconds"] = time.perf_counter() - start + preprocessing
    save_panel(folder, "N", meta, data)

    if split.seed == 42:
        penalty, tau, _ = meta["chosen"]["O6"]
        ref = make_record(split, k=k, f=f, center=split.center_seed, penalty=penalty,
                          multiplier=tau, degree=4)
        ref["part"] = log["PW"]
        obs = observations(split)
        u, h = views["PW"]
        for model in SWITCHES:
            scores = local_path(x, z, degrees, labels, u, h, f, model, [penalty])[0]
            evaluate(ref, obs, model, scores * tau)
        np.testing.assert_allclose(ref["test"]["O6"], meta["test"]["O6"])
        save_panel(folder, "H", ref, obs)
        save_prototypes(split, pixels, folder)
