import jax
import jax.numpy as jnp
from jax import jit, lax, vmap


def sigma(x):
    return 1.0 / (1.0 + jnp.exp(-x))


def step_one(D0, D1, c0, c1, p1, p2, alpha, beta, update_c):
    # OLD values → policies
    pi0, pi1 = sigma(beta * D0), sigma(beta * D1)
    s0, s1 = 2 * pi0 - 1, 2 * pi1 - 1
    mu1 = (2 * p1 - 1) * pi0 + (1 - p1)
    mu2 = 1 - mu1
    phi1 = (2 * p2 - 1) * pi1 + (1 - p2)

    # targets/contrasts
    t01, t02 = p1 * phi1, (1 - p1) * phi1
    ct0 = 0.5 * (t01 + t02)  # = phi1/2
    tbar0 = pi0 * t01 + (1 - pi0) * t02
    d0 = t01 - t02  # = (2p1-1)*phi1

    t11, t12 = p2, 1 - p2
    ct1 = 0.5
    tbar1 = pi1 * t11 + (1 - pi1) * t12
    d1 = t11 - t12  # = (2p2-1)

    c0_eff = jnp.where(update_c, c0, 0.5 * phi1)
    c1_eff = jnp.where(update_c, c1, 0.5)

    # Δ updates (explicit Euler)
    D0n = (1 - alpha * 0.5) * D0 + alpha * (s0 * (ct0 - c0_eff) + 0.5 * d0)
    D1n = (1 - alpha * 0.5 * mu1) * D1 + alpha * mu1 * (s1 * (ct1 - c1_eff) + 0.5 * d1)

    # c updates (explicit; use OLD Δ)
    c0n = jnp.where(
        update_c, c0 + ((alpha / 2) * (tbar0 - c0) - (alpha / 4) * s0 * D0), c0_eff
    )
    c1n = jnp.where(
        update_c,
        c1 + mu1 * ((alpha / 2) * (tbar1 - c1) - (alpha / 4) * s1 * D1),
        c1_eff,
    )

    Rbar = mu1 * phi1
    return (D0n, D1n, c0n, c1n), (D0n, D1n, c0n, c1n, Rbar)


@jit
def simulate_mean_field_batched(p1, p2, alpha, beta, N, D0, D1, c0, c1, update_c=True):
    """Batched over leading dimension of D0/D1/c0/c1 (shape [B])."""

    def scan_one(init):
        (D0, D1, c0, c1) = init
        carry0 = (D0, D1, c0, c1)

        def body(carry, _):
            (D0, D1, c0, c1) = carry
            (D0n, D1n, c0n, c1n), outs = step_one(
                D0, D1, c0, c1, p1, p2, alpha, beta, update_c
            )
            return (D0n, D1n, c0n, c1n), outs

        (_, _, _, _), outs = lax.scan(body, carry0, xs=None, length=N)
        return outs  # (D0s, D1s, c0s, c1s, Rbars) with shape [N]

    # vmap over batch dimension
    outs_batched = vmap(scan_one)((D0, D1, c0, c1))
    # outs_batched dims: (5, B, N) → unpack to dict if you prefer
    D0s, D1s, c0s, c1s, Rbars = outs_batched
    return {"Delta0": D0s, "Delta1": D1s, "c0": c0s, "c1": c1s, "Rbar": Rbars}


# Example:
B = 4096
D0 = jnp.zeros(B)
D1 = jnp.zeros(B)
c0 = jnp.zeros(B)
c1 = jnp.zeros(B)
out = simulate_mean_field_batched(
    0.7, 0.7, 0.02, 4.0, 1000, D0, D1, c0, c1, update_c=True
)
# out["Rbar"] has shape [B, N]
