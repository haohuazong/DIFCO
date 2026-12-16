"""Regression tests for the inner Gaussian convection closure."""

import pytest
import torch

from difco import resolve
from difco.core.config import NumericalParameters, PhysicalParameters
from difco.core.types import WindState
from difco.wake import DifferentiableFarmModel
from difco.wake.superposition import _convection_from_moments, gaussian_mixture_convection_speed_mps

DTYPE = torch.float64


def single_source(weights, iterations=None):
    widths = torch.full_like(weights, 40.0)
    return gaussian_mixture_convection_speed_mps(
        weights, torch.zeros_like(weights), widths, widths,
        torch.full_like(weights, 7.0), weights.new_tensor(8.0),
        iterations=iterations, minimum_radicand=1e-12,
    )


def test_convection_limits_and_branch():
    # For one Gaussian, M2/M1 = weight / 2. The two roots for weight 24
    # are 2 and 6 m/s, with the larger root connected to free flow.
    weights = torch.tensor([[0.0, 24.0, 32.0]], dtype=DTYPE)
    torch.testing.assert_close(single_source(weights), weights.new_tensor([8, 6, 4]))
    torch.testing.assert_close(single_source(weights, 0), weights.new_tensor([8, 7, 7]))
    with pytest.raises(ValueError, match="No real convection"):
        single_source(weights + 0.1)
    # Use exact moments here. Gaussian quadrature factors can round a
    # double root to a small positive discriminant on some platforms.
    one = torch.ones(1, dtype=DTYPE)
    with pytest.raises(ValueError, match="positive discriminant"):
        _convection_from_moments(
            one, (16 * one).requires_grad_(), one[None, :], 8 * one, 1e-12 * one, None,
        )
    weights.requires_grad_()
    grad = torch.autograd.grad(single_source(weights[:, :2]).sum(), weights)[0]
    torch.testing.assert_close(grad, weights.new_tensor([[0, -0.125, 0]]))


def test_convection_power_and_gradients():
    physics = PhysicalParameters.from_set("set_legacy", inflow_profile="power_law")
    states = [WindState(8, 270, 0.077), WindState(9, 264, 0.08)]
    xy = torch.tensor([[0., 0.], [560., 15.], [1120., -10.]], dtype=DTYPE, requires_grad=True)
    yaw = torch.tensor([[0.12, -0.1, 0.0], [-0.2, 0.04, 0.0]], dtype=DTYPE, requires_grad=True)

    def power(count, pos, angles):
        model = DifferentiableFarmModel(
            physics, NumericalParameters(smooth_convection_iterations=count),
            gradient_checkpoint_min_turbines=100,
        )
        rose = model.evaluate_wind_rose(pos, angles, states)
        return torch.stack([s.turbine_power_mw for s in rose.state_results])

    result = power(None, xy, yaw)
    grads = torch.autograd.grad(result.sum(), (xy, yaw))
    with torch.no_grad():
        converged = power(100, xy, yaw)
        torch.testing.assert_close(result, converged, rtol=1e-10, atol=1e-11)
        order = [2, 0, 1]
        shifted = power(None, xy[order] + 150, yaw[:, order])
        torch.testing.assert_close(shifted, result[:, order])
        for i, step in enumerate((1e-3, 1e-6)):
            inputs = [xy.clone(), yaw.clone()]
            inputs[i][0, 0] += step
            plus = power(None, *inputs).sum()
            inputs[i][0, 0] -= 2 * step
            minus = power(None, *inputs).sum()
            torch.testing.assert_close(grads[i][0, 0], (plus-minus)/(2*step), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("example", ["single-prediction", "calibration"])
def test_convection_selection(example):
    assert resolve(example)["convection_iterations"] == 2
    assert resolve(example, convection_iterations=None)["convection_iterations"] is None
    with pytest.raises(ValueError, match="convection_iterations"):
        resolve(example, convection_iterations=-1)
