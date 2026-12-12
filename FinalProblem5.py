
# =====================================================================
# Problem 5
# =====================================================================

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# constants

B = 7.619964                    # hbar^2 / m_e, eV Angstrom^2
HBAR = 6.582119569e-16          # eV s
EPS0 = 8.8541878128e-12         # F/m
C_LIGHT = 299792458.0           # m/s

# two-band model (eV, Angstrom)
alpha = B / 2
Delta = 2.00
P = 8.00

# linear optics
eps_r = 4 + 3j
hw = 2.00                       # eV

# second-harmonic polarization
chi = 100e-12                   # m/V
E0 = 1e7                        # V/m

# 600 DPI save

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


# ---------------------------------------------------------------------
# Problem 5(a)
# ---------------------------------------------------------------------

def H_two_band(q):
    """2x2 two-band Hamiltonian at wave vector q"""
    return alpha * q**2 * np.eye(2) + np.array([[Delta / 2, P * q], [P * q, -Delta / 2]])


def E_exact(q):
    return np.linalg.eigvalsh(H_two_band(q))


def E_quadratic(q):
    """(E_valence, E_conduction) from second-order perturbation theory"""
    return -Delta / 2 + (alpha - P**2 / Delta) * q**2, Delta / 2 + (alpha + P**2 / Delta) * q**2


# ---------------------------------------------------------------------
# Problem 5(c)
# ---------------------------------------------------------------------

def chi2_tensor():
    """chi_ijk = chi when (i, j, k) is a permutation of (x, y, z), zero otherwise"""
    X = np.zeros((3, 3, 3))
    for i, j, k in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        X[i, j, k] = chi
    return X


def P2_of_t(e_hat, wt):
    """second-order polarization P(t) for a field along e_hat, C/m^2"""
    E_t = E0 * np.outer(np.cos(wt), e_hat)
    return EPS0 * np.einsum("ijk,tj,tk->ti", chi2_tensor(), E_t, E_t)


if __name__ == "__main__":

    # =================================================================
    # Problem 5(a)
    # =================================================================

    m_c = (B / 2) / (alpha + P**2 / Delta)
    m_v = (B / 2) / (alpha - P**2 / Delta)
    print("Problem 5(a)")
    print(f"  alpha = B/2 = {alpha:.6f} eV A^2, P^2/Delta = {P**2 / Delta:.6f} eV A^2")
    print(f"  conduction: hbar^2/(2 m_c) = alpha + P^2/Delta = {alpha + P**2 / Delta:.6f} eV A^2 -> m_c/m_e = {m_c:.6f}")
    print(f"  valence:    hbar^2/(2 m_v) = alpha - P^2/Delta = {alpha - P**2 / Delta:.6f} eV A^2 -> m_v/m_e = {m_v:.6f}")
    print(f"  hole mass m_h/m_e = -m_v/m_e = {-m_v:.6f}")
    herm = max(np.max(np.abs(H_two_band(q) - H_two_band(q).T)) for q in np.linspace(-0.12, 0.12, 25))
    print(f"  max|H - H^T| over 25 q in [-0.12, 0.12] = {herm:.2e}")
    print(f"  {'dq (1/A)':>9} {'m_c (fd)':>12} {'m_v (fd)':>12} {'m_c err':>10} {'m_v err':>10}")
    for dq in [0.002, 0.001, 0.0005]:
        Em, E0_, Ep = E_exact(-dq), E_exact(0.0), E_exact(dq)
        d2 = (Ep - 2 * E0_ + Em) / dq**2
        mv_fd, mc_fd = B / d2[0], B / d2[1]
        print(f"  {dq:>9.4f} {mc_fd:>12.8f} {mv_fd:>12.8f} {mc_fd - m_c:>10.2e} {mv_fd - m_v:>10.2e}")
    q_scale = Delta / (2 * P)
    print(f"  expansion parameter 2 P |q| / Delta; equals 1 at |q| = Delta/(2P) = {q_scale:.4f} 1/A")
    print(f"  {'|q| (1/A)':>9} {'2P|q|/Delta':>12} {'E_c exact':>10} {'E_c quad':>10} {'E_v exact':>10} {'E_v quad':>10}")
    for q in [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        ev, ec = E_exact(q)
        qv, qc = E_quadratic(q)
        print(f"  {q:>9.3f} {2 * P * q / Delta:>12.3f} {ec:>10.5f} {qc:>10.5f} {ev:>10.5f} {qv:>10.5f}")

    # plot
    qs = np.linspace(-0.12, 0.12, 481)
    Ex = np.array([E_exact(q) for q in qs])
    Qv, Qc = E_quadratic(qs)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(qs, Ex[:, 1], color="tab:red", lw=2, label="conduction, exact")
    ax.plot(qs, Ex[:, 0], color="tab:blue", lw=2, label="valence, exact")
    ax.plot(qs, Qc, color="tab:red", ls="--", lw=1.2, label=f"conduction, quadratic ($m_c$ = {m_c:.4f} $m_e$)")
    ax.plot(qs, Qv, color="tab:blue", ls="--", lw=1.2, label=f"valence, quadratic ($m_v$ = {m_v:.4f} $m_e$)")
    for x in (-q_scale, q_scale):
        ax.axvline(x, color="gray", lw=0.8, ls=":")
    ax.text(q_scale, 0, r" $|q| = \Delta/2\mathcal{P}$", fontsize=8, color="gray")
    ax.set_xlabel(r"q ($\AA^{-1}$)")
    ax.set_ylabel("E (eV)")
    ax.set_title(r"Two-band model, $\Delta$ = 2 eV, $\mathcal{P}$ = 8 eV $\AA$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_png_600dpi(fig, "problem5_two_band.png")

    # =================================================================
    # Problem 5(b)
    # =================================================================

    N = np.sqrt(eps_r)
    n, kap = N.real, N.imag
    R = abs((N - 1) / (N + 1)) ** 2
    omega = hw / HBAR
    alpha_abs = 2 * kap * omega / C_LIGHT
    print("\nProblem 5(b)")
    print(f"  eps_r = {eps_r}, |eps_r| = {abs(eps_r):.6f}")
    print(f"  n = sqrt((|eps| + eps1)/2) = {np.sqrt((abs(eps_r) + eps_r.real) / 2):.6f}, "
          f"kappa = sqrt((|eps| - eps1)/2) = {np.sqrt((abs(eps_r) - eps_r.real) / 2):.6f}")
    print(f"  numpy sqrt: N = {n:.6f} + {kap:.6f} i; check N^2 = {N**2:.6f}")
    print(f"  R = |(N - 1)/(N + 1)|^2 = {R:.6f}")
    print(f"  omega = {omega:.6e} rad/s, vacuum wavelength = {2 * np.pi * C_LIGHT / omega * 1e9:.3f} nm")
    print(f"  alpha_abs = 2 kappa omega / c = {alpha_abs:.6e} m^-1")
    print(f"  1/e intensity penetration depth = {1e9 / alpha_abs:.4f} nm")

    # =================================================================
    # Problem 5(c)
    # =================================================================

    pref = EPS0 * chi * E0**2
    print("\nProblem 5(c)")
    print(f"  eps0 chi E0^2 = {pref:.6e} C/m^2")
    wt = np.linspace(0, 2 * np.pi, 2001)[:-1]
    print(f"  {'field':>6} {'DC amplitude P0 (C/m^2)':>40} {'peak 2w amplitude P2w (C/m^2)':>40} {'|P2w|':>11}")
    fits = {}
    for lab, e in [("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])]:
        e_hat = np.array(e, float) / np.linalg.norm(e)
        P_dc = pref * np.array([e_hat[1] * e_hat[2], e_hat[2] * e_hat[0], e_hat[0] * e_hat[1]])
        P_2w = P_dc.copy()
        fits[lab] = (e_hat, P_dc, P_2w)
        fmt = lambda v: "(" + ", ".join(f"{x:.4e}" for x in v) + ")"
        print(f"  {lab:>6} {fmt(P_dc):>40} {fmt(P_2w):>40} {np.linalg.norm(P_2w):>11.4e}")

    # fit check
    e_hat, P_dc, P_2w = fits["[111]"]
    trace = P2_of_t(e_hat, wt)
    M = np.column_stack([np.ones_like(wt), np.cos(wt), np.sin(wt), np.cos(2 * wt), np.sin(2 * wt)])
    coef, *_ = np.linalg.lstsq(M, trace, rcond=None)
    print(f"  fit of sampled [111] trace ({len(wt)} samples over one optical period):")
    for i, comp in enumerate("xyz"):
        c0, c1, s1, c2, s2 = coef[:, i]
        print(f"    P_{comp}: DC {c0:.6e}, cos w {c1:.1e}, sin w {s1:.1e}, cos 2w {c2:.6e}, sin 2w {s2:.1e}")
    print(f"    max|fit DC - analytic| = {np.max(np.abs(coef[0] - P_dc)):.2e}, "
          f"max|fit 2w - analytic| = {np.max(np.abs(coef[3] - P_2w)):.2e} C/m^2, "
          f"max residual = {np.max(np.abs(M @ coef - trace)):.2e}")
    for lab in ["[100]", "[110]"]:
        e_hat, P_dc, _ = fits[lab]
        tr = P2_of_t(e_hat, wt)
        print(f"  {lab}: max|P(t) - P0 (1 + cos 2wt)| over samples = "
              f"{np.max(np.abs(tr - np.outer(1 + np.cos(2 * wt), P_dc))):.2e} C/m^2")
    d14 = chi / 2
    print(f"  d14 = chi_xyz / 2 = {d14:.3e} m/V = {d14 * 1e12:.1f} pm/V")
