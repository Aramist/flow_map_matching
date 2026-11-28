"""Data-driven self-distillation objectives from arXiv:2505.18825, Eqs. 13–15.

Conventions follow https://github.com/nmboffi/flow-maps (py/common/losses.py):
X(x,s,t) = x + (t-s)*v(x,s,t), with v = model.evaluate_velocity.
All targets use the current model; there is no separate teacher or EMA model.
Unlike the reference's optional weighted/normalized objectives, these implement
exactly the squared flow-map residuals in the equations, plus the diagonal term.
Each component averages squared errors over its assigned examples and event dimensions.
"""

from collections.abc import Callable
from typing import Literal

import torch
from torch import nn

Schedule = Callable[[torch.Tensor], torch.Tensor]  # Elementwise [B] -> [B].
StopgradType = Literal["none", "convex", "full"]


def broadcast_time(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape times [B] to [B, 1, ...] for states [B, *event_shape]."""
    return values.reshape(values.shape[0], *([1] * (x.ndim - 1)))


def _squared_norm_mean(residual: torch.Tensor) -> torch.Tensor:
    # residual: [B, *event_shape], e.g. [B, 2, frequency, frames]; result: scalar.
    return residual.flatten(1).square().mean()


def _check_stopgrad(stopgrad_type: str, *, eulerian: bool = False) -> None:
    choices = {"none", "convex", "full"} if eulerian else {"none", "convex"}
    if stopgrad_type not in choices:
        raise ValueError(f"stopgrad_type must be one of {sorted(choices)}")


def _interpolants(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    alpha: Schedule,
    alpha_dot: Schedule,
    beta: Schedule,
    beta_dot: Schedule,
    gamma: Schedule,
    gamma_dot: Schedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return I_s, I_t, and dot(I_t), all [B, *event_shape], sharing one noise draw."""
    if x_0.shape != x_1.shape or x_0.ndim < 2 or x_0.shape[0] == 0:
        raise ValueError(
            "x_0 and x_1 must have matching nonempty [B, *event_shape] shapes"
        )
    if s.shape != (x_0.shape[0],) or t.shape != s.shape:
        raise ValueError("s and t must each have shape [B]")
    if torch.any(s > t):
        raise ValueError("Self-distillation requires s <= t for each example")
    z = torch.randn_like(x_0)  # [B, *event_shape]; the same z defines the entire path.
    I_s = (
        broadcast_time(alpha(s), x_0) * x_0
        + broadcast_time(beta(s), x_0) * x_1
        + broadcast_time(gamma(s), x_0) * z
    )
    I_t = (
        broadcast_time(alpha(t), x_0) * x_0
        + broadcast_time(beta(t), x_0) * x_1
        + broadcast_time(gamma(t), x_0) * z
    )
    I_t_dot = (
        broadcast_time(alpha_dot(t), x_0) * x_0
        + broadcast_time(beta_dot(t), x_0) * x_1
        + broadcast_time(gamma_dot(t), x_0) * z
    )
    return I_s, I_t, I_t_dot


def _diagonal_loss(
    model: nn.Module,
    I_t: torch.Tensor,
    I_t_dot: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    # I_t, I_t_dot, v_tt: [B, *event_shape]; t: [B]. Always train the diagonal v.
    return _squared_norm_mean(model.evaluate_velocity(I_t, t, t) - I_t_dot)


def _num_diagonal(batch_size: int, diag_fraction: float) -> int:
    """First floor(diag_fraction * B) examples are diagonal; the rest are off-diagonal."""
    if not 0 <= diag_fraction <= 1:
        raise ValueError("diag_fraction must be between 0 and 1")
    return int(diag_fraction * batch_size)


def lsd_loss(
    model: nn.Module,
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    alpha: Schedule,
    alpha_dot: Schedule,
    beta: Schedule,
    beta_dot: Schedule,
    gamma: Schedule,
    gamma_dot: Schedule,
    *,
    stopgrad_type: StopgradType = "none",
    diag_fraction: float = 0.75,
) -> torch.Tensor:
    """Lagrangian Self-Distillation (Eq. 13), averaged over sampled pairs.

    x_0/x_1: [B, *event_shape]; s/t: [B], s <= t; return: scalar.
    The first floor(diag_fraction*B) examples fit the diagonal velocity; only the
    remaining examples fit the off-diagonal residual. Empty components are skipped.
    Residual: partial_t X(I_s,s,t) - v(X(I_s,s,t),t,t), plus diagonal loss.
    The partial derivative holds I_s and s fixed. ``none`` differentiates through
    both branches; ``convex`` detaches the diagonal-velocity target evaluated at
    the mapped state (including the mapped-state dependence of that target).
    """
    _check_stopgrad(stopgrad_type)
    s, t = (
        s.detach(),
        t.detach(),
    )  # Sampled times are fixed inputs, not model parameters.
    I_s, I_t, I_t_dot = _interpolants(
        x_0, x_1, s, t, alpha, alpha_dot, beta, beta_dot, gamma, gamma_dot
    )
    num_diag = _num_diagonal(I_s.shape[0], diag_fraction)
    diag_part = (_diagonal_loss(model, I_t[:num_diag], I_t_dot[:num_diag], t[:num_diag])
                 if num_diag else I_s.new_zeros(()))
    # Diagonal states: [B_diag, *event_shape]; off-diagonal states: [B_off, *event_shape].
    I_s, s, t = I_s[num_diag:], s[num_diag:], t[num_diag:]
    if I_s.shape[0] == 0:
        return diag_part
    X_st, partial_t = torch.func.jvp(
        lambda end: model(I_s, s, end), (t,), (torch.ones_like(t),)
    )
    # X_st, partial_t, target: [B, *event_shape]. Preserve parameter gradients in JVP.
    if stopgrad_type == "convex":
        with torch.no_grad():
            target = model.evaluate_velocity(X_st.detach(), t, t)
    else:
        target = model.evaluate_velocity(X_st, t, t)
    return _squared_norm_mean(partial_t - target) + diag_part


def esd_loss(
    model: nn.Module,
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    alpha: Schedule,
    alpha_dot: Schedule,
    beta: Schedule,
    beta_dot: Schedule,
    gamma: Schedule,
    gamma_dot: Schedule,
    *,
    stopgrad_type: StopgradType = "none",
    diag_fraction: float = 0.75,
) -> torch.Tensor:
    """Eulerian Self-Distillation (Eq. 14), plus diagonal velocity fitting.

    x_0/x_1: [B, *event_shape]; s/t: [B], s <= t; return: scalar.
    The first floor(diag_fraction*B) examples fit the diagonal velocity; only the
    remaining examples fit the off-diagonal residual. Empty components are skipped.
    Residual: partial_s X(I_s,s,t) + D_x X(I_s,s,t) v(I_s,s,s).
    I_s is held fixed in the partial_s derivative; do not differentiate I_s(s).
    ``none`` trains every term; ``convex`` detaches only v(I_s,s,s); ``full``
    detaches the entire advective term D_x X * v (as in the JAX reference).
    No explicit spatial Jacobian is constructed.
    """
    _check_stopgrad(stopgrad_type, eulerian=True)
    s, t = s.detach(), t.detach()
    I_s, I_t, I_t_dot = _interpolants(
        x_0, x_1, s, t, alpha, alpha_dot, beta, beta_dot, gamma, gamma_dot
    )
    num_diag = _num_diagonal(I_s.shape[0], diag_fraction)
    diag_part = (_diagonal_loss(model, I_t[:num_diag], I_t_dot[:num_diag], t[:num_diag])
                 if num_diag else I_s.new_zeros(()))
    # Diagonal states: [B_diag, *event_shape]; off-diagonal states: [B_off, *event_shape].
    I_s, s, t = I_s[num_diag:], s[num_diag:], t[num_diag:]
    if I_s.shape[0] == 0:
        return diag_part

    # b_s and both residual terms have shape [B, *event_shape].
    if stopgrad_type == "none":
        b_s = model.evaluate_velocity(I_s, s, s)
    else:
        with torch.no_grad():
            b_s = model.evaluate_velocity(I_s, s, s)
    if stopgrad_type == "full":
        _, partial_s = torch.func.jvp(
            lambda start: model(I_s, start, t), (s,), (torch.ones_like(s),)
        )
        # Forward AD still computes the JVP under no_grad, without retaining its reverse graph.
        with torch.no_grad():
            _, advective = torch.func.jvp(lambda x: model(x, s, t), (I_s,), (b_s,))
        residual = partial_s + advective.detach()
    else:
        # Joint direction (b_s, 1) computes D_x X*b_s + partial_s X in one JVP.
        _, residual = torch.func.jvp(
            lambda x, start: model(x, start, t), (I_s, s), (b_s, torch.ones_like(s))
        )

    euler_part = _squared_norm_mean(residual)
    return euler_part + diag_part


def psd_loss(
    model: nn.Module,
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    alpha: Schedule,
    alpha_dot: Schedule,
    beta: Schedule,
    beta_dot: Schedule,
    gamma: Schedule,
    gamma_dot: Schedule,
    *,
    stopgrad_type: StopgradType = "none",
    diag_fraction: float = 0.75,
    u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Progressive Self-Distillation (Eq. 15), plus diagonal velocity fitting.

    x_0/x_1: [B, *event_shape]; s/t/u: [B], s <= u <= t; return: scalar.
    The first floor(diag_fraction*B) examples fit the diagonal velocity; only the
    remaining examples fit the off-diagonal residual. Empty components are skipped.
    Residual: X(I_s,s,t) - X(X(I_s,s,u),u,t). If u is omitted, draw it uniformly
    between each pair of endpoints. ``none`` trains both branches; ``convex``
    detaches the composed two-step target. This is the unscaled map residual,
    not the reference's optional velocity-normalized PSD residual.
    """
    _check_stopgrad(stopgrad_type)
    s, t = s.detach(), t.detach()
    I_s, I_t, I_t_dot = _interpolants(
        x_0, x_1, s, t, alpha, alpha_dot, beta, beta_dot, gamma, gamma_dot
    )
    # An explicit u refers to the original full batch [B], just like s and t.
    if u is not None:
        u = u.detach()
        if u.shape != s.shape or torch.any((u < s) | (u > t)):
            raise ValueError("u must have shape [B] with s <= u <= t")
    num_diag = _num_diagonal(I_s.shape[0], diag_fraction)
    diag_part = (_diagonal_loss(model, I_t[:num_diag], I_t_dot[:num_diag], t[:num_diag])
                 if num_diag else I_s.new_zeros(()))
    # Diagonal states: [B_diag, *event_shape]; off-diagonal states: [B_off, *event_shape].
    I_s, s, t = I_s[num_diag:], s[num_diag:], t[num_diag:]
    if I_s.shape[0] == 0:
        return diag_part
    u = s + torch.rand_like(s) * (t - s) if u is None else u[num_diag:]
    student = model(I_s, s, t)  # [B, *event_shape].
    if stopgrad_type == "convex":
        with torch.no_grad():
            target = model(model(I_s, s, u), u, t)
    else:
        target = model(model(I_s, s, u), u, t)
    return _squared_norm_mean(student - target) + diag_part
