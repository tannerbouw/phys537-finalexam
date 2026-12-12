
# Problem 2

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# constants (eV, Angstrom, s, C)

B = 7.619964                    # hbar^2 / m_e, eV Angstrom^2
HBAR = 6.582119569e-16          # eV s
E_CHARGE = 1.602176634e-19      # C
CM2_TO_A2 = 1e16                # 1 cm^2 = 1e16 Angstrom^2

# 2DEG
n_s_cm2 = 1e14                  # cm^-2
n_s = n_s_cm2 / CM2_TO_A2       # Angstrom^-2
g_spin = 2

# 1D chain
a = 3.00                        # Angstrom
eps0 = 0.0                      # eV
t = -1.00                       # eV
dk = 0.0200                     # Angstrom^-1

# 600 DPI save

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


# Problem 2(a)-(b)

def count_states_in_disk(L, kF):
    """number of states (with spin) inside |k| <= kF for an L x L box"""
    nmax = int(np.ceil(kF * L / (2 * np.pi))) + 1
    n = np.arange(-nmax, nmax + 1)
    nx, ny = np.meshgrid(n, n)
    k2 = (2 * np.pi / L) ** 2 * (nx**2 + ny**2)
    return g_spin * np.count_nonzero(k2 <= kF**2)


def g_A(E):
    """2D density of states per area (with spin), constant for E > 0"""
    return np.where(E > 0, 1.0 / (np.pi * B), 0.0)


# Problem 2(c)-(d)

def E_chain(k):
    return eps0 + 2 * t * np.cos(k * a)


def v_chain(k):
    """group velocity (1/hbar) dE/dk, Angstrom/s"""
    return -2 * t * a * np.sin(k * a) / HBAR


def kF_of_nu(nu):
    return nu * np.pi / (2 * a)


def I_analytic(nu, dk):
    """closed-form current in amperes"""
    return 4 * E_CHARGE * t / (np.pi * HBAR) * np.sin(kF_of_nu(nu) * a) * np.sin(dk * a)


def I_midpoint(nu, dk, N):
    """current from an N-point midpoint sum over the shifted occupied states"""
    kF = kF_of_nu(nu)
    h = 2 * kF / N
    k_mid = -kF + (np.arange(N) + 0.5) * h
    return -E_CHARGE / np.pi * np.sum(v_chain(k_mid + dk)) * h


if __name__ == "__main__":


    # Problem 2(a)

    kF = np.sqrt(2 * np.pi * n_s)
    EF = B * kF**2 / 2
    print("Problem 2(a)")
    print(f"  n_s = {n_s_cm2:.3e} cm^-2 = {n_s:.6e} A^-2")
    print(f"  k_F = sqrt(2 pi n_s) = {kF:.6f} A^-1 = {kF * 1e10:.6e} m^-1")
    print(f"  E_F = hbar^2 kF^2 / (2 m) = {EF:.6f} eV")
    print(f"  lattice-point count check, 2 x #{{k = (2pi/L)(nx,ny), |k| <= kF}} vs n_s L^2:")
    print(f"  {'L (A)':>8} {'counted N':>11} {'n_s L^2':>11} {'ratio':>9}")
    for L in [200.0, 500.0, 1000.0, 2000.0]:
        N_count = count_states_in_disk(L, kF)
        print(f"  {L:>8.0f} {N_count:>11d} {n_s * L**2:>11.1f} {N_count / (n_s * L**2):>9.5f}")

    # Problem 2(b)


    gA = 1.0 / (np.pi * B)
    print("\nProblem 2(b)")
    print(f"  g_A = m / (pi hbar^2) = 1/(pi B) = {gA:.6e} states eV^-1 A^-2 "
          f"= {gA * CM2_TO_A2:.6e} states eV^-1 cm^-2")
    print(f"  g_A in SI = {gA * 1e20 / E_CHARGE:.6e} states J^-1 m^-2")
    E_grid = np.linspace(0, EF, 200001)
    n_num = np.trapezoid(g_A(E_grid + 1e-15), E_grid)
    U_num = np.trapezoid(E_grid * g_A(E_grid + 1e-15), E_grid)
    print(f"  integral_0^EF g_A dE = {n_num:.10e} A^-2 (n_s = {n_s:.10e}), rel. error {n_num / n_s - 1:.2e}")
    print(f"  mean kinetic energy <E> = integral E g_A dE / n_s = {U_num / n_num:.6f} eV "
          f"(E_F/2 = {EF / 2:.6f} eV)")

    # Problem 2(c)

    nu = 1.0
    print("\nProblem 2(c)")
    print(f"  k_F(nu) = nu pi / (2a); nu = 1 -> k_F = {kF_of_nu(nu):.6f} A^-1 = pi/(2a)")
    print(f"  v(k) = -2 t a sin(ka)/hbar; max |v| = 2|t|a/hbar = {2 * abs(t) * a / HBAR * 1e-10:.6e} m/s")
    I_exact = I_analytic(nu, dk)
    print(f"  I = (4 e t / (pi hbar)) sin(nu pi/2) sin(dk a); prefactor 4 e |t| / (pi hbar) = "
          f"{4 * E_CHARGE * abs(t) / (np.pi * HBAR):.6e} A")
    print(f"  dk a = {dk * a:.4f}, sin(dk a) = {np.sin(dk * a):.8f}")
    print(f"  analytic I(nu = 1) = {I_exact:.8e} A = {I_exact * 1e6:.5f} uA")
    print(f"  {'N':>6} {'I_midpoint (A)':>16} {'I_mid - I_exact (A)':>20} {'rel. error':>11}")
    for N in [1000, 2000, 4000]:
        I_mid = I_midpoint(nu, dk, N)
        print(f"  {N:>6d} {I_mid:>16.10e} {I_mid - I_exact:>20.3e} {I_mid / I_exact - 1:>11.2e}")
    v_shift_mean = np.mean(v_chain(np.linspace(-kF_of_nu(nu), kF_of_nu(nu), 4001) + dk))
    print(f"  mean electron velocity of the shifted occupied set = {v_shift_mean * 1e-10:+.5e} m/s "
          f"(electrons drift toward +x)")

    # Problem 2(d)


    print("\nProblem 2(d)")
    print(f"  {'nu':>5} " + " ".join(f"{'dk=' + str(x):>14}" for x in [0.02, 0.2, 0.5, 1.0]))
    for nu_i in [0.5, 1.0, 1.5, 2.0]:
        print(f"  {nu_i:>5.2f} " + " ".join(f"{I_midpoint(nu_i, x, 4000):>14.5e}" for x in [0.02, 0.2, 0.5, 1.0]))
    print("  (amperes, 4000-point midpoint rule; nu = 2 row is the filled band)")
    print(f"  filled band, analytic sin(kF a) = sin(pi) = {np.sin(kF_of_nu(2.0) * a):.2e}")

    # plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    k = np.linspace(-np.pi / a, np.pi / a, 801)
    ax1.plot(k, E_chain(k), color="k", lw=1.2, label=r"$E(k) = 2t\cos ka$")
    kF1 = kF_of_nu(1.0)
    occ0 = np.abs(k) <= kF1
    occ1 = np.abs(k - dk * 10) <= kF1
    ax1.plot(k[occ0], E_chain(k[occ0]), color="tab:blue", lw=5, alpha=0.35, label=r"occupied, $\nu = 1$, before")
    ax1.plot(k[occ1], E_chain(k[occ1]), color="tab:red", lw=2, label=r"after shift (drawn as $10\,\Delta k$)")
    ax1.set_xlabel(r"k ($\AA^{-1}$)")
    ax1.set_ylabel("E (eV)")
    ax1.set_title("Half-filled chain, rigid shift of the occupied interval")
    ax1.legend(fontsize=8)
    nus = np.linspace(0, 2, 401)
    ax2.plot(nus, I_analytic(nus, dk) * 1e6, color="tab:blue", lw=1.5, label="analytic")
    nus_c = np.linspace(0.1, 1.9, 10)
    ax2.plot(nus_c, [I_midpoint(x, dk, 4000) * 1e6 for x in nus_c], "ko", ms=4, label="midpoint, N = 4000")
    ax2.axhline(0, color="gray", lw=0.6)
    ax2.set_xlabel(r"electrons per site $\nu$ (incl. spin)")
    ax2.set_ylabel(r"current I ($\mu$A)")
    ax2.set_title(rf"Chain current, $\Delta k$ = {dk} $\AA^{{-1}}$, t = {t} eV, a = {a} $\AA$")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    save_png_600dpi(fig, "problem2_chain_current.png")
