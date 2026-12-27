"""Fit a crack-aligned operator to the prescribed FE simulations."""

from pathlib import Path

import numpy as np
import torch

from .dataset import STAGES
from .operator import FatigueOperator, build_query, group_frames, load_vector, notch_frames

ABAR_SCALE = 0.1
STEPS = {"modeI": 40000, "modeII": 40000, "branching": 80000}


def compress_abar(history):
    return np.log1p(history / ABAR_SCALE)


def expand_abar(value):
    return np.expm1(value) * ABAR_SCALE


def fit(data, output, seed, device, steps=None, batch_points=20000):
    """Initialize and fit one network. The terminal-life coefficients stay fixed during Adam."""
    steps = STEPS[data.problem] if steps is None else steps
    if steps < 1 or batch_points < 1:
        raise ValueError("The step and query counts must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    mode_i = data.problem == "modeI"
    basis_size = 45 if mode_i else 90
    arch = dict(trunk_width=128 if mode_i else 256, trunk_frame="ligament" if mode_i else "tip")
    model = FatigueOperator(len(data.sensors), n_basis=basis_size, **arch).to(device)
    n = len(data.alpha0)
    field0 = torch.as_tensor(data.alpha0[:, data.sensors].copy(), device=device)
    load = load_vector(data.labels, np.arange(n), device)
    model.set_load_scaling(load)

    # Cases with the same notch share one evaluation of the trunk.
    frames = notch_frames(data.alpha0, data.coords)
    notch = torch.as_tensor(frames[:, 4], dtype=torch.float32, device=device)
    unique, group = group_frames(frames)
    frames_t = torch.as_tensor(unique, dtype=torch.float32, device=device)
    group_t = torch.as_tensor(group, device=device)
    query = build_query(data.coords, STAGES.astype(np.float32), device)
    target = torch.as_tensor(
        np.stack([data.alpha.reshape(n, -1), compress_abar(data.abar).reshape(n, -1)]),
        dtype=torch.float32,
        device=device,
    )
    inv = target.reshape(2, -1).var(dim=1).clamp(min=1e-8).pow(-0.5)
    weights = (inv / inv.mean()).view(2, 1, 1)
    # Draw half the batch from points with damage in at least one training simulation.
    zone = torch.nonzero((target[0] > 0.02).any(dim=0)).squeeze(1)
    batch = min(batch_points, len(query))
    focused = int(round(batch * 0.5)) if zone.numel() else 0
    valid = None
    if not data.valid.all():
        valid = torch.as_tensor(
            np.repeat(data.valid, len(data.coords), axis=1), dtype=torch.float32, device=device
        )

    log_cycles = torch.as_tensor(np.log(np.maximum(data.cycles, 1.0)), dtype=torch.float32, device=device)
    model.set_life_scaling(load, notch, log_cycles[:, -1])
    model.life_linear.requires_grad_(False)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    for step in range(1, steps + 1):
        idx = torch.randint(0, len(query), (batch - focused,), device=device)
        if focused:
            local = torch.randint(0, zone.numel(), (focused,), device=device)
            idx = torch.cat([idx, zone[local]])
        basis = model.basis_framed(query[idx], frames_t)
        coef = model.coefficients(field0, load)
        pred = model.squash(torch.einsum("fbk,bqk->fbq", coef, basis[group_t]))
        error = (pred - target[:, :, idx]) ** 2 * weights
        if valid is None:
            field_loss = error.mean()
        else:
            mask = valid[:, idx]
            field_loss = (error * mask).sum() / mask.sum().clamp(min=1.0) / 2
        loss = field_loss + 0.1 * ((model.cycles(field0, load, notch) - log_cycles) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1, steps) or step % 1000 == 0:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            print(f"Seed {seed}  step {step}/{steps}  loss {loss.item():.5g}", flush=True)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            problem=data.problem,
            seed=seed,
            n_sensors=len(data.sensors),
            n_basis=basis_size,
            n_life_points=len(STAGES),
            arch=arch,
            bound_alpha=True,
        ),
        output,
    )
