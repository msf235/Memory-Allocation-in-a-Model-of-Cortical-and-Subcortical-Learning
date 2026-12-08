import matplotlib.pyplot as plt
import numpy as np


def sigma(x):  # logistic
    return 1.0 / (1.0 + np.exp(-x))


def simulate_mean_field(
    p1: float,
    p2: float,
    alpha: float,
    beta: float,
    N: int,
    init_delta=(0.0, 0.0, 0.0),
    init_c=(0.0, 0.0, 0.0),
    update_c: bool = True,
):
    """
    Mean-field SARSA(1) dynamics for the two-stage task.

    Equations used (per state k, with visitation μ_k):
      Δ_k' = (1 - α μ_k/2) Δ_k
             + α μ_k [ (2π_k-1)(c_{t,k}-c_k) + 0.5 (t_{k,1}-t_{k,2}) ]
      c_k' = c_k + μ_k [ (α/2)(t̄_k - c_k) - (α/4)(2π_k-1) Δ_k ]

    with π_k = σ(β Δ_k),
         μ_0 = 1,
         μ_1 = (2p1-1) π_0 + (1-p1),  μ_2 = 1 - μ_1,
         φ_1 = (2p2-1) π_1 + (1-p2),
         t_{0,1}=p1 φ_1,  t_{0,2}=(1-p1) φ_1,  c_{t,0}=φ_1/2,
         t_{1,1}=p2,      t_{1,2}=1-p2,        c_{t,1}=1/2,
         t_{2,1}=t_{2,2}=0,                    c_{t,2}=0.
    """
    D0, D1, D2 = init_delta
    c0, c1, c2 = init_c

    Delta0 = np.zeros(N)
    Delta1 = np.zeros(N)
    Delta2 = np.zeros(N)
    C0 = np.zeros(N)
    C1 = np.zeros(N)
    C2 = np.zeros(N)
    Rbar = np.zeros(N)
    PI0 = np.zeros(N)
    PI1 = np.zeros(N)
    MU1 = np.zeros(N)

    for n in range(N):
        # Policies
        pi0 = sigma(beta * D0)
        pi1 = sigma(beta * D1)
        pi2 = sigma(beta * D2)
        sbar0, sbar1, sbar2 = 2 * pi0 - 1, 2 * pi1 - 1, 2 * pi2 - 1

        # Visitation and success
        mu1 = (2 * p1 - 1) * pi0 + (1 - p1)
        mu2 = 1.0 - mu1
        phi1 = (2 * p2 - 1) * pi1 + (1 - p2)

        # Targets and contrasts
        # S0
        t01, t02 = p1 * phi1, (1 - p1) * phi1
        ct0 = 0.5 * (t01 + t02)  # = φ1/2
        tbar0 = pi0 * t01 + (1 - pi0) * t02  # = μ1 φ1
        d0 = t01 - t02  # = (2p1 - 1) φ1
        # S1
        t11, t12 = p2, 1 - p2
        ct1 = 0.5
        tbar1 = pi1 * t11 + (1 - pi1) * t12  # = φ1
        d1 = t11 - t12  # = (2p2 - 1)
        # S2
        ct2 = 0.0
        tbar2 = 0.0
        d2 = 0.0

        # Optionally pin baselines to fixed-point approximations
        if not update_c:
            c0_eff, c1_eff, c2_eff = 0.5 * phi1, 0.5, 0.0
        else:
            c0_eff, c1_eff, c2_eff = c0, c1, c2

        # ---- Δ updates (with μ and covariance term 0.5*(t1 - t2)) ----
        phi1 = (2 * p2 - 1) * sigma(beta * D1) + 1 - p2
        # D0_new = (1 - alpha * 0.5) * D0 + alpha * (sbar0 * (ct0 - c0_eff) + 0.5 * d0)
        D0_new = (1 - alpha * 0.5) * D0 + alpha * (sbar0 * (ct0 - c0_eff) + 0.5 * d0)
        D1_new = (1 - alpha * 0.5 * mu1) * D1 + alpha * mu1 * (
            sbar1 * (ct1 - c1_eff) + 0.5 * d1
        )
        D2_new = (1 - alpha * 0.5 * mu2) * D2 + alpha * mu2 * (
            sbar2 * (ct2 - c2_eff) + 0.5 * d2
        )

        # ---- c updates (mean-field) or hold at approximations ----
        if update_c:
            c0_new = c0 + ((alpha / 2) * (tbar0 - c0) - (alpha / 4) * sbar0 * D0)
            c1_new = c1 + mu1 * ((alpha / 2) * (tbar1 - c1) - (alpha / 4) * sbar1 * D1)
            c2_new = c2 + mu2 * ((alpha / 2) * (tbar2 - c2) - (alpha / 4) * sbar2 * D2)
        else:
            c0_new, c1_new, c2_new = c0_eff, c1_eff, c2_eff

        # Log
        Delta0[n], Delta1[n], Delta2[n] = D0_new, D1_new, D2_new
        C0[n], C1[n], C2[n] = c0_new, c1_new, c2_new
        Rbar[n] = mu1 * phi1
        PI0[n], PI1[n], MU1[n] = pi0, pi1, mu1
        D0, D1, D2 = D0_new, D1_new, D2_new
        c0, c1, c2 = c0_new, c1_new, c2_new

    return {
        "Delta0": Delta0,
        "Delta1": Delta1,
        "Delta2": Delta2,
        "c0": C0,
        "c1": C1,
        "c2": C2,
        "Rbar": Rbar,
        "pi0": PI0,
        "pi1": PI1,
        "mu1": MU1,
    }


# --------- quick demo ----------
if __name__ == "__main__":
    # p1, p2 = 0.7, 0.8
    p1, p2 = 0.7, 0.7
    # alpha, beta = 0.01, 6.0
    alpha, beta = 0.02, 4.0
    N = 1000
    # out = simulate_mean_field(p1, p2, alpha, beta, N, update_c=False)
    out = simulate_mean_field(p1, p2, alpha, beta, N, update_c=True)

    # plt.figure(figsize=(7, 4))
    # plt.plot(out["Delta1"])
    # plt.xlabel("Episode")
    # plt.ylabel("Δ1 (S1: Q(a1)-Q(a2))")
    # plt.title("Mean-field Δ1 trajectory")
    # plt.tight_layout()
    # plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(out["Rbar"])
    plt.xlabel("Episode")
    plt.ylabel("Expected reward (success probability)")
    plt.title("Mean-field expected reward")
    plt.tight_layout()
    plt.show()
