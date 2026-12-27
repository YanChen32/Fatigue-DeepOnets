"""Predict the phase field, accumulated fatigue history and cycle count."""

from pathlib import Path

import numpy as np
import torch

from .dataset import STAGES, check_grid, grid
from .operator import FatigueOperator, build_query, load_vector, notch_frames
from .train import compress_abar, expand_abar


def load_model(path, problem, n_sensors, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("problem", problem) != problem or state["n_sensors"] != n_sensors:
        raise ValueError(f"Checkpoint {path} does not match {problem}")
    model = FatigueOperator(
        n_sensors=n_sensors, n_basis=state["n_basis"], n_life_points=state["n_life_points"], **state["arch"]
    )
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict(problem, checkpoints, source, device="cpu", query_coords=None, chunk=65536):
    """Predict on a user-supplied mesh or the evaluation grid of the paper."""
    paths = [Path(path).resolve() for path in checkpoints]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Provide one or more distinct checkpoints")
    coords, sensors, output = grid(problem)
    with np.load(source, allow_pickle=False) as z:
        check_grid(z["coords"], coords)
        initial = np.asarray(z["alpha0"], np.float32)
        labels = {k: np.asarray(z[k], float).reshape(1) for k in ("Umax", "R")}
    if initial.shape != (len(coords),) or not np.isfinite(initial).all() or (initial >= 0.9).sum() < 2:
        raise ValueError("The initial field must describe a resolved notch on the input grid")
    if not np.isfinite(list(labels.values())).all() or labels["Umax"][0] <= 0 or labels["R"][0] >= 1:
        raise ValueError("Expected positive peak displacement and a finite load ratio below one")

    output = output if query_coords is None else np.asarray(query_coords, np.float32)
    if output.ndim != 2 or output.shape[1] != 2 or not len(output) or not np.isfinite(output).all():
        raise ValueError("Expected a nonempty array of (x, y) query coordinates")
    a0 = torch.as_tensor(initial[sensors][None], device=device)
    load = load_vector(labels, [0], device)
    frame = torch.as_tensor(notch_frames(initial[None], coords), dtype=torch.float32, device=device)
    stages = STAGES.astype(np.float32)
    query = build_query(output, stages, device)
    phase = np.zeros(len(query))
    history = np.zeros(len(query))
    log_cycles = []
    for path in paths:
        model = load_model(path, problem, len(sensors), device)
        coef = model.coefficients(a0, load)
        log_cycles.append(model.cycles(a0, load, frame[:, 4])[0].cpu().numpy())
        for start in range(0, len(query), chunk):
            part = slice(start, start + chunk)
            basis = model.basis_framed(query[part], frame)[0]
            fields = model.squash(torch.einsum("fbk,qk->fbq", coef, basis))[:, 0].cpu().numpy()
            phase[part] += fields[0]
            # Apply the lower bound in physical units before averaging in log space.
            history[part] += compress_abar(np.maximum(expand_abar(fields[1]), -0.0999))

    n = len(paths)
    shape = (len(stages), len(output))
    return dict(
        coords=output,
        s=stages,
        alpha=(phase / n).reshape(shape),
        abar=expand_abar(history / n).reshape(shape),
        cycles=np.exp(np.mean(log_cycles, axis=0)),
    )
