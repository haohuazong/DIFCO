"""Coordinate transforms and pairwise wind-frame geometry."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def rotate_to_wind_frame(
    positions_m: Tensor,
    direction_from_deg: float | Tensor,
) -> Tensor:
    """Rotate [N, 2] map coordinates into one or more MATLAB wind frames.

    The supplied MATLAB code evaluates Gamma = WindDirection - 270 degrees
    and right-multiplies row coordinates by
    [[cos(Gamma), sin(Gamma)], [-sin(Gamma), cos(Gamma)]].
    This function preserves that convention exactly.
    """

    if positions_m.ndim != 2 or positions_m.shape[-1] != 2:
        raise ValueError("positions_m must have shape [n_turbines, 2].")

    direction = torch.as_tensor(
        direction_from_deg,
        dtype=positions_m.dtype,
        device=positions_m.device,
    )
    gamma = (direction - 270.0) * (math.pi / 180.0)
    cosine = torch.cos(gamma)
    sine = torch.sin(gamma)
    rotation = torch.stack(
        (
            torch.stack((cosine, sine), dim=-1),
            torch.stack((-sine, cosine), dim=-1),
        ),
        dim=-2,
    )
    return torch.einsum("nd,...de->...ne", positions_m, rotation)


def pairwise_separations(wind_frame_positions_m: Tensor) -> tuple[Tensor, Tensor]:
    """Return source-to-receiver streamwise and crosswind matrices.

    Returned tensors have shape [source, receiver]. A positive streamwise
    separation means that the receiver lies downstream of the source.
    """

    if wind_frame_positions_m.ndim < 2 or wind_frame_positions_m.shape[-1] != 2:
        raise ValueError(
            "wind_frame_positions_m must have shape [..., n_turbines, 2]."
        )

    x_m = wind_frame_positions_m[..., 0]
    y_m = wind_frame_positions_m[..., 1]
    streamwise_m = x_m.unsqueeze(-2) - x_m.unsqueeze(-1)
    crosswind_m = y_m.unsqueeze(-2) - y_m.unsqueeze(-1)
    return streamwise_m, crosswind_m
