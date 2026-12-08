r"""
Policy Complexity (Mutual Information I(S;A)) estimators in PyTorch.

This module provides two practical estimators of I(S;A) for a stochastic policy
\pi_\theta(a|s) that you can sample from and evaluate log-probabilities for:

1) Exact Monte Carlo (O(N^2)) using the empirical state distribution.
2) An efficient in-batch lower bound (InfoNCE / NWJ-style) using negatives
   from the current minibatch (O(B^2) per batch), suitable for large datasets.

Both estimators only require two capabilities from your policy:
- sample_and_log_prob(s): returns an action sample a ~ \pi(a|s) and log \pi(a|s)
- log_prob(s, a): returns log \pi(a|s)

You can connect any policy here, including one that depends on a learned
library of target trajectories and a separate action-prediction model.
A minimal example Gaussian policy is provided at the bottom.

Author: You + ChatGPT
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Interfaces
# -----------------------------------------------------------------------------


class PolicyLike(Protocol):
    def sample_and_log_prob(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Draw a from \pi(a|s) and return (a, log_pi(a|s)).
        Shapes:
          s: [B, ...]
          returns a: [B, A], logp: [B]
        """
        ...

    def log_prob(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        r"""Evaluate log \pi(a|s). Shapes: s:[B,...], a:[B,A] -> logp:[B]."""
        ...


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def _logmeanexp(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Stable log(mean(exp(x))) along dim."""
    m = x.max(dim=dim, keepdim=True).values
    return (x - m).exp().mean(dim=dim).log() + m.squeeze(dim)


@dataclass
class MIResult:
    mi: float  # scalar MI estimate in nats
    mi_bits: float  # scalar MI estimate in bits
    details: dict  # extra diagnostics


# -----------------------------------------------------------------------------
# Estimators
# -----------------------------------------------------------------------------


def mi_exact_mc(
    policy: PolicyLike,
    states: list[Any],
    num_action_samples: int = 1,
    batch_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> MIResult:
    r"""Exact Monte Carlo estimator of I(S;A) using the empirical p(s).

    I(S;A) = E_{p(s)} E_{\pi(a|s)} [ log \pi(a|s) - log p(a) ],
    with p(a) = E_{p(s)}[ \pi(a|s) ]. We approximate expectations with samples
    over the provided `states` and K action samples per state.

    Complexity: O(N^2) to evaluate the marginal p(a) exactly over the empirical
    state distribution (N = number of states).

    Args:
      policy: object implementing PolicyLike
      states: [N, ...] tensor of states sampled from p(s) (dataset or rollouts)
      num_action_samples: K action samples per state
      batch_size: optional batching over states to control memory
      device: optional device override
    Returns:
      MIResult with MI in nats and bits.
    """
    # states = states if device is None else states.to(device)
    N = len(states)

    # Collect K action samples and logp(a|s) for every state.
    all_a = []  # [N, K, A]
    all_lp = []  # [N, K]
    if batch_size is None:
        batch_size = N
    assert isinstance(batch_size, int)

    for i in range(0, N, batch_size):
        sb = states[i : i + batch_size]
        # B = sb.shape[0]
        B = len(sb)
        a_b = []
        lp_b = []
        for _ in range(num_action_samples):
            a, lp = policy.sample_and_log_prob(sb)
            a_b.append(a)
            lp_b.append(lp)
        all_a.append(torch.stack(a_b, dim=1))  # [B, K, A]
        all_lp.append(torch.stack(lp_b, dim=1))  # [B, K]

    A = torch.cat(all_a, dim=0)  # [N, K, A]
    LP = torch.cat(all_lp, dim=0)  # [N, K]

    # Compute log marginal p(a) for every sampled a, using the full empirical p(s).
    # For each a_{n,k}, log p(a) = log( (1/N) * sum_j pi(a_{n,k}|s_j) ).
    log_p_a = []
    for i in range(0, N, batch_size):
        a_chunk = A[i : i + batch_size]  # [B, K, A]
        B = a_chunk.shape[0]
        a_flat = a_chunk.reshape(B * num_action_samples, -1)  # [B*K, A]
        # Evaluate log pi(a|s_j) for ALL s_j in one go by broadcasting.
        # We'll loop over states in batches to avoid OOM.
        lps_list = []
        for j in range(0, N, batch_size):
            sj = states[j : j + batch_size]  # [B2, ...]
            B2 = sj.shape[0]
            sj_rep = sj.unsqueeze(1).repeat(1, a_flat.size(0), *([1] * (sj.dim() - 1)))
            sj_rep = sj_rep.reshape(B2 * a_flat.size(0), *sj.shape[1:])
            a_rep = (
                a_flat.unsqueeze(0).repeat(B2, 1, 1).reshape(B2 * a_flat.size(0), -1)
            )
            lp = policy.log_prob(sj_rep, a_rep).reshape(B2, a_flat.size(0))  # [B2, B*K]
            lps_list.append(lp)
        lps_all = torch.cat(lps_list, dim=0)  # [N, B*K]
        log_marg = _logmeanexp(lps_all, dim=0)  # [B*K]
        log_p_a.append(log_marg.reshape(B, num_action_samples))

    LOG_P_A = torch.cat(log_p_a, dim=0)  # [N, K]

    # MI estimate: average over n,k of (log pi(a|s) - log p(a)).
    mi_nats = (LP - LOG_P_A).mean().item()
    mi_bits = mi_nats / torch.log(torch.tensor(2.0)).item()

    return MIResult(
        mi=mi_nats,
        mi_bits=mi_bits,
        details={
            "N_states": int(N),
            "K_actions": int(num_action_samples),
            "estimator": "exact_mc",
        },
    )


def mi_inbatch_nce(
    policy: PolicyLike,
    states: torch.Tensor,
    num_epochs: int = 1,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    shuffle: bool = True,
) -> MIResult:
    r"""Efficient in-batch lower bound on I(S;A) (InfoNCE-style).

    For each minibatch {s_i}_{i=1..B}, sample a_i ~ \pi(a|s_i), and compute

      I >= E[ log pi(a_i|s_i) - log( (1/B) * sum_j pi(a_i|s_j) ) ].

    The denominator uses the batch as a Monte Carlo estimator of the marginal p(a).
    This is a *lower bound* that becomes tight as batch size approaches dataset size.

    Returns MI in nats and bits plus diagnostics.
    """
    if device is None:
        device = states.device

    N = states.shape[0]
    idx = torch.arange(N, device=states.device)
    total, count = 0.0, 0

    for epoch in range(num_epochs):
        if shuffle:
            perm = torch.randperm(N, device=states.device)
            idx_epoch = idx[perm]
        else:
            idx_epoch = idx

        for i in range(0, N, batch_size):
            ids = idx_epoch[i : i + batch_size]
            sb = states[ids].to(device)
            B = sb.shape[0]

            a, logp_pos = policy.sample_and_log_prob(sb)  # [B,A], [B]

            # Compute matrix of log pi(a_i | s_j) for all i,j in batch.
            # We'll expand s over i and a over j to get [B,B].
            s_exp = (
                sb.unsqueeze(1)
                .expand(B, B, *sb.shape[1:])
                .reshape(B * B, *sb.shape[1:])
            )
            a_exp = a.unsqueeze(0).expand(B, B, a.shape[-1]).reshape(B * B, a.shape[-1])
            logp_mat = policy.log_prob(s_exp, a_exp).reshape(B, B)  # [B, B]

            # log marginal for each a_i using in-batch states as proposal.
            logp_marg = _logmeanexp(logp_mat, dim=0)  # [B]

            mi_batch = (logp_pos - logp_marg).mean()
            total += mi_batch.item() * B
            count += B

    mi_nats = total / count if count > 0 else 0.0
    mi_bits = mi_nats / torch.log(torch.tensor(2.0)).item()

    return MIResult(
        mi=mi_nats,
        mi_bits=mi_bits,
        details={
            "N_states": int(N),
            "batch_size": int(batch_size),
            "epochs": int(num_epochs),
            "estimator": "inbatch_nce_lower_bound",
        },
    )


# -----------------------------------------------------------------------------
# Example components (placeholders) to illustrate how your policy might look
# when it depends on (1) a target-trajectory library and (2) an action model.
# -----------------------------------------------------------------------------


class TargetLibrary(nn.Module):
    """Example target-trajectory library.

    Given a state s (or time-step index, or observation embedding), return a
    feature z that conditions the policy. Replace this with your actual
    library lookup / attention over trajectories.
    """

    def __init__(self, state_dim: int, z_dim: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, z_dim)
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.enc(s)


class ActionPredictor(nn.Module):
    """Parameterized model to predict action distribution params from (s, z).

    Here we produce mean and log-std of a Gaussian. Swap this out to match your
    action space (e.g., TanhNormal, Beta, Categorical, etc.).
    """

    def __init__(self, state_dim: int, z_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * act_dim),
        )
        self.act_dim = act_dim

    def forward(
        self, s: torch.Tensor, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([s, z], dim=-1)
        out = self.net(h)
        mu, log_std = out.split(self.act_dim, dim=-1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        return mu, log_std


class GaussianPolicy(nn.Module):
    """Example policy that composes a target library with an action predictor.

    Implements the PolicyLike interface required by the MI estimators.
    """

    def __init__(self, state_dim: int, act_dim: int, z_dim: int = 32):
        super().__init__()
        self.lib = TargetLibrary(state_dim, z_dim)
        self.pred = ActionPredictor(state_dim, z_dim, act_dim)
        self.act_dim = act_dim

    def _dist(self, s: torch.Tensor) -> torch.distributions.Normal:
        z = self.lib(s)
        mu, log_std = self.pred(s, z)
        std = log_std.exp()
        return torch.distributions.Normal(mu, std)

    def sample_and_log_prob(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self._dist(s)
        a = d.rsample()  # reparameterized sample
        logp = d.log_prob(a).sum(dim=-1)
        return a, logp

    def log_prob(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        d = self._dist(s)
        return d.log_prob(a).sum(dim=-1)


# -----------------------------------------------------------------------------
# Linear Gaussian policies with controllable mutual information
# -----------------------------------------------------------------------------


class LinearGaussianPolicy(nn.Module):
    r"""A simple linear-Gaussian policy: a | s ~ N(W s + b, diag(sigma^2)).


    By adjusting the norm of W (state coupling) and noise level sigma, you can
    control I(S;A). Larger ||W|| and smaller sigma -> higher MI; the opposite
    -> lower MI. This class implements PolicyLike.
    """

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        W: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        noise_log_std: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if W is None:
            W = torch.zeros(act_dim, state_dim)
        if b is None:
            b = torch.zeros(act_dim)
        if noise_log_std is None:
            noise_log_std = torch.zeros(act_dim)  # std=1 by default
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)
        self.noise_log_std = nn.Parameter(noise_log_std, requires_grad=False)

    def _dist(self, s: torch.Tensor) -> torch.distributions.Normal:
        mu = F.linear(s, self.W, self.b)  # s @ W^T + b
        std = self.noise_log_std.exp()
        return torch.distributions.Normal(mu, std)

    def sample_and_log_prob(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self._dist(s)
        a = d.rsample()
        logp = d.log_prob(a).sum(dim=-1)
        return a, logp

    def log_prob(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        d = self._dist(s)
        return d.log_prob(a).sum(dim=-1)


def make_high_mi_policy(
    state_dim: int,
    act_dim: int,
    W_scale: float = 3.0,
    noise_std: float = 0.05,
    seed: int = 0,
) -> LinearGaussianPolicy:
    r"""Construct a high-MI linear Gaussian policy.


    High MI via large state coupling (||W||) and very small observation noise.
    """
    torch.manual_seed(seed)
    W = (W_scale / (state_dim**0.5)) * torch.randn(act_dim, state_dim)
    b = torch.zeros(act_dim)
    noise_log_std = torch.log(torch.full((act_dim,), noise_std))
    return LinearGaussianPolicy(
        state_dim, act_dim, W=W, b=b, noise_log_std=noise_log_std
    )


def make_low_mi_policy(
    state_dim: int,
    act_dim: int,
    W_scale: float = 0.0,
    noise_std: float = 2.0,
    seed: int = 0,
) -> LinearGaussianPolicy:
    """Construct a low-MI linear Gaussian policy.


    Low MI via (almost) no dependence on s and large noise.
    """
    torch.manual_seed(seed)
    if W_scale == 0.0:
        W = torch.zeros(act_dim, state_dim)
    else:
        W = (W_scale / (state_dim**0.5)) * torch.randn(act_dim, state_dim)
    b = torch.zeros(act_dim)
    noise_log_std = torch.log(torch.full((act_dim,), noise_std))
    return LinearGaussianPolicy(
        state_dim, act_dim, W=W, b=b, noise_log_std=noise_log_std
    )


# -----------------------------------------------------------------------------
# Minimal usage example (compare high vs. low MI policies)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    N, S, A = 4096, 16, 4
    states = torch.randn(N, S)

    high_pi = make_high_mi_policy(S, A, W_scale=3.0, noise_std=0.05)
    low_pi = make_low_mi_policy(S, A, W_scale=0.0, noise_std=2.0)

    # Scalable lower bound
    res_high = mi_inbatch_nce(high_pi, states, num_epochs=1, batch_size=256)
    res_low = mi_inbatch_nce(low_pi, states, num_epochs=1, batch_size=256)
    print(
        "High-MI (in-batch lower bound): ",
        res_high.mi,
        "nats (",
        res_high.mi_bits,
        "bits)",
    )
    print(
        "Low-MI (in-batch lower bound): ",
        res_low.mi,
        "nats (",
        res_low.mi_bits,
        "bits)",
    )

    # Exact MC on a smaller subset (quadratic cost)
    small_states = states[:256]
    res_high_exact = mi_exact_mc(high_pi, small_states, num_action_samples=1)
    res_low_exact = mi_exact_mc(low_pi, small_states, num_action_samples=1)
    print(
        "High-MI (exact MC): ",
        res_high_exact.mi,
        "nats (",
        res_high_exact.mi_bits,
        "bits)",
    )
    print(
        "Low-MI (exact MC): ",
        res_low_exact.mi,
        "nats (",
        res_low_exact.mi_bits,
        "bits)",
    )
