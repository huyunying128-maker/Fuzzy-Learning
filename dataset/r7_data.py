"""Prepare the R7 training pools and keep the inner transformations fixed at refit."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


NAMES = {"C": "concrete", "S": "superconductivity", "M": "mnist"}
SHAPES = {"C": (1030, 8), "S": (21263, 81), "M": (60000, 784)}
SOURCES = {
    "C": ("uci/Concrete_Data.xls",
          "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
          "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"),
    "S": ("uci/train.csv",
          "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
          "4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3"),
    "M": ("mnist.npz",
          "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
          "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
}
PREPARED = {"C": "concrete.csv", "S": "superconductivity.csv", "M": "mnist_full.npz"}


def resolve_input(root: Path, code: str, download: bool = False) -> Path:
    """Accept the repository's processed data or the original benchmark files."""
    relative, url, expected = SOURCES[code]
    dest = root / relative
    if dest.is_file():
        return dest
    if download:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if code != "M":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                name = next(n for n in archive.namelist() if Path(n).name == dest.name)
                data = archive.read(name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected file from {url}. Check the dataset version.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest
    for path in (root / dest.name, root / PREPARED[code], root / "processed" / PREPARED[code]):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {dest} or {PREPARED[code]}. Use --download to fetch the raw data.")


def load_pool(code: str, path: Path) -> tuple[np.ndarray, np.ndarray]:
    if code == "M":
        with np.load(path, allow_pickle=False) as data:
            if "x_train" in data:
                x, y = data["x_train"], data["y_train"]
            else:
                x, y = data["x"], data["y"]
        if len(x) != 60000 or len(y) != 60000:
            raise ValueError("Use only the 60,000 MNIST training images. Run with --download.")
        x = x.reshape(len(x), -1)
        if x.dtype.kind == "f" and x.max() <= 1.0:
            x = np.rint(255.0 * x)
        if x.min() < 0 or x.max() > 255 or not np.isfinite(x).all():
            raise ValueError("Invalid MNIST pixels.")
        x, y = x.astype(np.uint8), y.astype(int).reshape(-1)
        if not np.array_equal(np.unique(y), np.arange(10)):
            raise ValueError("MNIST labels must cover digits 0 through 9.")
    else:
        frame = pd.read_excel(path) if path.suffix.lower() in (".xls", ".xlsx") else pd.read_csv(path)
        raw = frame.to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError(f"Non-finite entry in {path}")
        x, y = raw[:, :-1], raw[:, -1].astype(float)
    if x.shape != SHAPES[code] or len(y) != len(x):
        raise ValueError(f"Expected {SHAPES[code]} in {path}, found {x.shape}")
    return x, y


@dataclass
class Split:
    code: str
    seed: int
    y: np.ndarray
    fit: np.ndarray
    valid: np.ndarray
    train: np.ndarray
    test: np.ndarray
    linear: np.ndarray | None
    x: np.ndarray

    @property
    def center_seed(self) -> int:
        return self.seed if self.code == "S" else self.seed + 1000

    def stages(self):
        yield "validation", self.fit, self.valid
        yield "refit", self.train, self.test


def make_split(code: str, seed: int, raw: np.ndarray, y: np.ndarray) -> Split:
    labels = y if code == "M" else None
    outer, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=labels)
    fit, valid = train_test_split(outer, test_size=0.2, random_state=seed,
                                  stratify=y[outer] if labels is not None else None)
    train = np.r_[fit, valid]
    linear = None
    if code == "M":
        pixels = raw.astype(np.float64) / 255.0
        mean = pixels[fit].mean(axis=0)
        centered = pixels[fit] - mean
        _, vectors = eigh(centered.T @ centered, subset_by_index=[720, 783])
        del centered
        x = (pixels - mean) @ vectors[:, ::-1]
    else:
        linear = StandardScaler().fit(raw[fit]).transform(raw).astype(float)
        x = linear
        if code == "C":
            logged = raw.astype(float)
            if np.any(logged[:, -1] <= 0):
                raise ValueError("Concrete age in days must be positive.")
            logged[:, -1] = np.log(logged[:, -1])
            x = StandardScaler().fit(logged[fit]).transform(logged)
    return Split(code, seed, y, fit, valid, train, test, linear, x)
