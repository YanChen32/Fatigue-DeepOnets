"""Interpolate the recorded FE fields at equal fractions of crack growth."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
STAGES = np.linspace(0.05, 1.0, 16)
TRAIN_SIZE = {"modeI": 36, "modeII": 36, "branching": 60}


@dataclass
class TrainingSet:
    problem: str
    coords: np.ndarray
    sensors: np.ndarray
    labels: dict
    alpha0: np.ndarray
    alpha: np.ndarray
    abar: np.ndarray
    cycles: np.ndarray
    valid: np.ndarray


def grid(problem):
    """Return the training queries, branch sensor indices and output queries."""
    with np.load(DATA / "grids.npz", allow_pickle=False) as z:
        coords = z[problem + "_coords"]
        sensors = z[problem + "_sensors"].astype(np.int64)
        output = z["modeI_reference"] if problem == "modeI" else coords
    return coords, sensors, output


def check_grid(actual, expected):
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-6, rtol=0):
        raise ValueError("The coordinates or their order differ from the prescribed grid")


def resample(fields, source):
    """Use the nearest recorded field outside the recorded interval."""
    out = np.empty((len(STAGES), fields.shape[1]), np.float32)
    for k, s in enumerate(STAGES):
        if s <= source[0]:
            out[k] = fields[0]
        elif s >= source[-1]:
            out[k] = fields[-1]
        else:
            j = np.searchsorted(source, s)
            w = (s - source[j - 1]) / (source[j] - source[j - 1])
            out[k] = (1 - w) * fields[j - 1] + w * fields[j]
    return out


def training_rows(problem):
    with (DATA / "training.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["problem"] == problem]
    if len(rows) != TRAIN_SIZE[problem] or len({r["tag"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid training design for {problem}")
    return rows


def load(problem, directory=None):
    """Use the bundled example if no directory is given, otherwise load the full training set."""
    rows = training_rows(problem)
    if directory is None:
        directory = DATA / problem
        rows = [r for r in rows if (directory / (r["tag"] + ".json")).is_file()]
        if len(rows) != 1:
            raise ValueError(f"Expected one training example for {problem}")
    directory = Path(directory)
    coords, sensors, _ = grid(problem)
    labels = {key: np.array([float(row[key]) for row in rows]) for key in ("Lc", "Umax", "R")}
    files = [directory / (row["tag"] + ".npz") for row in rows]
    for i, path in enumerate(files):
        if not path.is_file():
            raise FileNotFoundError(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
        if meta["tag"] != path.stem or any(float(meta[k]) != v[i] for k, v in labels.items()):
            raise ValueError(f"Training parameters disagree for {path.stem}")
        reason = gate_failure(meta)
        if reason:
            raise ValueError(f"{path.stem} failed the FE data checks. {reason}")

    shape = (len(rows), len(STAGES), len(coords))
    alpha0 = np.empty((len(rows), len(coords)), np.float32)
    alpha = np.empty(shape, np.float32)
    abar = np.empty_like(alpha)
    cycles = np.empty(shape[:2], float)
    valid = np.empty(shape[:2], bool)
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as z:
            check_grid(z["coords"], coords)
            recorded = z["recorded"]
            extension = z["extension"]
            # Stored cycle numbers start at one. An initial frame may be numbered zero.
            progress = extension[np.clip(recorded - 1, 0, len(extension) - 1)].astype(float)
            if progress[-1] <= 0 or not np.all(np.isfinite(progress)) or np.any(np.diff(progress) < 0):
                raise ValueError(f"Invalid crack growth in {path.name}")
            progress /= progress[-1]
            valid[i] = (STAGES >= progress[0] - 1e-9) & (STAGES <= progress[-1] + 1e-9)
            cycles[i] = np.interp(STAGES, progress, recorded)
            alpha0[i] = z["alpha0"]
            alpha[i] = resample(z["alpha"], progress)
            abar[i] = resample(z["abar"], progress)
    return TrainingSet(problem, coords, sensors, labels, alpha0, alpha, abar, cycles, valid)


def gate_failure(meta):
    """Return a reason string if the sample fails its acceptance gates."""
    gates = meta.get("gates", {})
    if gates.get("completed_target") is False:
        return "run stopped before the extension target"
    if gates.get("label_consistent") is False:
        return "the notch in the run does not match the Lc in its name"
    # Enforce irreversibility inside the crack, allowing the diffuse tails to relax.
    worst_alpha = gates.get("crack_monotonicity_min", gates.get("alpha_monotonicity_min"))
    if worst_alpha is not None and worst_alpha < -1e-3:
        return f"damage healed inside the crack by {abs(worst_alpha):.2e}"
    # The tolerance on accumulated fatigue history is relative to its peak.
    worst_abar = gates.get("abar_monotonicity_relative")
    if worst_abar is None:
        absolute = gates.get("abar_monotonicity_min")
        worst_abar = None if absolute is None else min(absolute, 0.0)
    if worst_abar is not None and worst_abar < -0.03:
        return f"accumulated variable decreased by " f"{abs(worst_abar) * 100:.1f}% of its peak"
    if gates.get("nonconverged_cycles"):
        return f"{len(gates['nonconverged_cycles'])} cycles did not converge"
    return None
