"""Spatiotemporally aligned DeepONet for cyclic loading of notched specimens."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(sizes, activation=nn.Tanh, final_activation=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or final_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class LoadEncoder(nn.Module):
    """Repeat the standardized loading features before the two hidden layers."""

    def __init__(self, n_scalars=3, repeat=32, width=64, depth=3, out=128):
        super().__init__()
        self.repeat = repeat
        self.net = mlp([n_scalars * repeat] + [width] * (depth - 1) + [out])

    def forward(self, scalars):  # (B, n_scalars)
        tiled = scalars.repeat_interleave(self.repeat, dim=-1)
        return self.net(tiled)  # (B, out)


def load_features(umax, ratio, driving_group=True):
    """Return displacement, signed load ratio and positive-half-cycle energy factor."""
    umax = np.asarray(umax, float)
    ratio = np.asarray(ratio, float)
    columns = [umax, ratio]
    if driving_group:
        columns.append((1.0 - np.maximum(ratio, 0.0) ** 2) * umax**2)
    return np.stack(columns, axis=-1)


def notch_frames(alpha0, coords, threshold=0.9):
    """Per sample: notch root, unit direction, length, and domain extent.

    Read from the initial field alone, so the frame needs no label and follows
    any notch the field describes. The axis is the principal direction of the
    damaged points rather than the line from the leftmost damaged point to the
    farthest: the band has a thickness, the leftmost point can sit off the
    crack plane by half of it, and that tilts the axis by a degree and a half --
    seven regularisation lengths at the far edge.

    Returns (n_samples, 6): root_x, root_y, dir_x, dir_y, notch length, and the
    distance from the root to the far edge of the domain along the axis.
    """
    coords = np.asarray(coords, float)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    out = np.zeros((len(alpha0), 6))
    for i, field in enumerate(alpha0):
        pts = coords[np.asarray(field) >= threshold]
        centre = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
        d = vt[0]
        proj = (pts - centre) @ d
        ends = [centre + d * proj.min(), centre + d * proj.max()]
        # the root is the end that touches the specimen boundary
        gap = [min(np.min(np.abs(e - lo)), np.min(np.abs(e - hi))) for e in ends]
        if gap[1] < gap[0]:
            d = -d
            ends = ends[::-1]
        root = ends[0]
        length = float(np.linalg.norm(ends[1] - ends[0]))
        extent = float(((coords - root) @ d).max())
        out[i] = (root[0], root[1], d[0], d[1], length, extent)
    return out


def group_frames(frames, decimals=6):
    """Distinct frames and, per sample, which one it uses."""
    unique, group = np.unique(np.round(frames, decimals), axis=0, return_inverse=True)
    return unique, np.asarray(group).reshape(-1)


class FatigueOperator(nn.Module):
    """Shared spatial basis for the phase and fatigue fields, with a separate life head."""

    def __init__(
        self,
        n_sensors,
        n_fields=2,
        n_basis=45,
        field_width=256,
        field_depth=9,
        load_repeat=32,
        load_out=128,
        trunk_width=128,
        trunk_depth=7,
        n_life_points=16,
        bound_alpha=True,
        load_transform=True,
        trunk_frame="physical",
        life_structured=True,
        life_residual=False,
        life_feature_set="quadratic",
    ):
        super().__init__()
        if trunk_frame not in ("physical", "ligament", "tip"):
            raise ValueError(f"Unknown trunk frame {trunk_frame!r}")
        if not (
            bound_alpha
            and load_transform
            and life_structured
            and n_life_points
            and not life_residual
            and life_feature_set == "quadratic"
        ):
            raise ValueError("Expected the bounded field model with a quadratic terminal-life law")
        self.trunk_frame = trunk_frame
        self.n_fields = n_fields
        self.n_basis = n_basis
        self.register_buffer("load_shift", torch.zeros(3))
        self.register_buffer("load_scale", torch.ones(3))

        # Depth counts linear maps including the output projection.
        self.field_branch = mlp([n_sensors] + [field_width] * field_depth)
        self.load_branch = LoadEncoder(n_scalars=3, repeat=load_repeat, out=load_out)
        latent = field_width + load_out
        self.fuse = mlp([latent, field_width, n_fields * n_basis])
        self.trunk = mlp([3] + [trunk_width] * (trunk_depth - 1) + [n_basis], final_activation=True)
        self.life_linear = nn.Linear(9, 1)
        self.life_shape = mlp([latent, field_width, n_life_points])
        self.register_buffer("life_shift", torch.zeros(9))
        self.register_buffer("life_scale", torch.ones(9))

    def basis(self, query):
        return self.trunk(query)

    def scaled_load(self, load):
        x = load.clone()
        x[:, 0] = torch.log(x[:, 0])
        x[:, 2] = torch.log(x[:, 2])
        return (x - self.load_shift) / self.load_scale

    def set_load_scaling(self, load):
        """Standardize load features on the training simulations."""
        with torch.no_grad():
            self.load_shift.zero_()
            self.load_scale.fill_(1.0)
            x = self.scaled_load(load)
            self.load_shift.copy_(x.mean(dim=0))
            self.load_scale.copy_(x.std(dim=0, unbiased=len(x) > 1).clamp(min=1e-3))

    def latent(self, alpha0, load):
        return torch.cat([self.field_branch(alpha0), self.load_branch(self.scaled_load(load))], dim=-1)

    def life_features(self, load, notch):
        """Second-order terms in log U, R and initial length (Eq. 25)."""
        u, r = torch.log(load[:, 0]), load[:, 1]
        return torch.stack([u, r, notch, u**2, r**2, notch**2, u * r, u * notch, r * notch], dim=1)

    def set_life_scaling(self, load, notch, log_life):
        """Standardise the life features and solve the linear part exactly."""
        with torch.no_grad():
            phi = self.life_features(load, notch)
            self.life_shift.copy_(phi.mean(dim=0))
            self.life_scale.copy_(phi.std(dim=0, unbiased=len(phi) > 1).clamp(min=1e-3))
            phi = (phi - self.life_shift) / self.life_scale
            design = torch.cat([phi, torch.ones_like(phi[:, :1])], dim=1)
            # Penalize all nine coefficients and the intercept.
            gram = design.T @ design + 1e-3 * torch.eye(design.shape[1], device=design.device)
            coef = torch.linalg.solve(gram, design.T @ log_life)
            self.life_linear.weight.copy_(coef[:-1].view(1, -1))
            self.life_linear.bias.copy_(coef[-1:])

    def cycles(self, alpha0, load, notch=None):
        """log of the cycle number at each life point. (B, n_life_points)."""
        latent = self.latent(alpha0, load)
        if notch is None:
            raise ValueError("a structured life head needs the notch length")
        phi = (self.life_features(load, notch) - self.life_shift) / self.life_scale
        log_life = self.life_linear(phi)
        steps = F.softplus(self.life_shape(latent)) + 1e-6
        fraction = torch.cumsum(steps, dim=-1) / steps.sum(dim=-1, keepdim=True)
        return log_life + torch.log(fraction)

    def frame_points(self, query, frames):
        """(Q, 3) query in physical coordinates -> (G, Q, 3) in each frame."""
        rx, ry, dx, dy, length, extent = [frames[:, k : k + 1] for k in range(6)]
        px = query[None, :, 0] - rx
        py = query[None, :, 1] - ry
        along = px * dx + py * dy
        across = py * dx - px * dy
        if self.trunk_frame == "tip":
            xi = along - length
        else:
            xi = (along - length) / (extent - length)
        return torch.stack([xi, across, query[None, :, 2].expand_as(xi)], dim=-1)

    def basis_framed(self, query, frames):
        """Trunk basis in each notch frame. -> (G, Q, n_basis)."""
        return self.trunk(self.frame_points(query, frames))

    def coefficients(self, alpha0, load):
        """(B, n_sensors), (B, n_load_features) -> (n_fields, B, n_basis)."""
        coef = self.fuse(self.latent(alpha0, load))
        return coef.view(-1, self.n_fields, self.n_basis).permute(1, 0, 2)

    def forward(self, alpha0, load, query):
        """-> (n_fields, B, Q). Query points need not lie on the sensor mesh."""
        out = torch.einsum("fbk,qk->fbq", self.coefficients(alpha0, load), self.basis(query))
        return self.squash(out)

    def squash(self, out):
        """Bound the phase field to [0, 1], leaving any other field alone."""
        return torch.cat([torch.sigmoid(out[:1]), out[1:]], dim=0)


def build_query(coords, life_values, device="cpu"):
    """Stack (x, y, s) for every coordinate at every life value.

    Returns a (n_life * n_nodes, 3) tensor ordered life-major, matching how the
    targets are flattened in ``train.py``.
    """
    coords = torch.as_tensor(coords, dtype=torch.float32, device=device)
    blocks = [
        torch.cat([coords, torch.full((coords.shape[0], 1), float(s), device=device)], dim=1)
        for s in life_values
    ]
    return torch.cat(blocks, dim=0)


def load_vector(labels, indices, device="cpu", driving_group=True):
    """The loading condition per sample, as the load branch expects."""
    features = load_features(labels["Umax"][indices], labels["R"][indices], driving_group=driving_group)
    return torch.as_tensor(features, dtype=torch.float32, device=device)
