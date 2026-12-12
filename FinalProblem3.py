
# Problem 3

import numpy as np
from scipy.optimize import minimize_scalar
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# parameters (Angstrom, eV)

d = 2.35
a = 4 * d / np.sqrt(3)
eps_s, eps_p, eps_sstar = -14.79, -7.59, -3.21
hbar2_over_m = 7.619964                               # eV Angstrom^2
ETA = {"ss_sigma": -1.40, "sp_sigma": 1.84, "pp_sigma": 3.24, "pp_pi": -0.81}
V = {key: eta * hbar2_over_m / d**2 for key, eta in ETA.items()}
Vss, Vsp, Vpps, Vppp = V["ss_sigma"], V["sp_sigma"], V["pp_sigma"], V["pp_pi"]
Vsstar_p = 2.94
lam = 0.044 / 1.5

BASIS = ["A s", "A px", "A py", "A pz", "A s*", "B s", "B px", "B py", "B pz", "B s*"]

# bond vectors

DELTAS = (a / 4) * np.array([[1, 1, 1],
                             [1, -1, -1],
                             [-1, 1, -1],
                             [-1, -1, 1]], dtype=float)
UNITS = DELTAS / np.linalg.norm(DELTAS, axis=1)[:, None]

h0 = np.diag([eps_s, eps_p, eps_p, eps_p, eps_sstar])

# L and Pauli matrices (from Homework4/problem2.py)

LX = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
LY = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
LZ = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
L_VEC, S_VEC = [LX, LY, LZ], [SX, SY, SZ]

# 600 DPI save

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


# Problem 3(b)


# from Homework4/problem1.py, with s* added
def t_bond(u):
    """5x5 A -> B hopping block (s, px, py, pz, s*) for bond direction u"""
    t = np.zeros((5, 5))
    t[0, 0] = Vss
    t[0, 1:4] = Vsp * u
    t[1:4, 0] = -Vsp * u
    t[1:4, 1:4] = Vppp * np.eye(3) + (Vpps - Vppp) * np.outer(u, u)
    t[4, 1:4] = Vsstar_p * u
    t[1:4, 4] = -Vsstar_p * u
    return t


T_BONDS = np.array([t_bond(u) for u in UNITS])


# from Homework4/problem1.py
def T_of_k(kappa):
    """sum of the four bond blocks times their Bloch phases"""
    phases = np.exp(1j * (2 * np.pi / a) * DELTAS @ np.asarray(kappa, dtype=float))
    return np.einsum("q,qij->ij", phases, T_BONDS)


# from Homework4/problem1.py
def H_of_k(kappa):
    """10x10 Bloch Hamiltonian at k = (2 pi / a) kappa"""
    T = T_of_k(kappa)
    return np.block([[h0, T], [T.conj().T, h0]])


def hermiticity_dev(H):
    return np.max(np.abs(H - H.conj().T))


# Problem 3(d)

def H_SO():
    """20x20 spin-orbit term (lambda/2) L.sigma on the p orbitals of both atoms"""
    H = np.zeros((20, 20), dtype=complex)
    for s, l in zip(S_VEC, L_VEC):
        L10 = np.zeros((10, 10), dtype=complex)
        L10[1:4, 1:4] = l
        L10[6:9, 6:9] = l
        H += np.kron(L10, s)
    return lam / 2 * H


# from Homework4/problem2.py
def degenerate_groups(E, tol=1e-8):
    groups, start = [], 0
    for i in range(1, len(E) + 1):
        if i == len(E) or E[i] - E[i - 1] > tol:
            groups.append((np.mean(E[start:i]), i - start))
            start = i
    return groups


# Problem 3(c)

def band(n, s):
    return np.linalg.eigvalsh(H_of_k([s, 0, 0]))[n]


if __name__ == "__main__":

    # Problem 3(a)

    print("Problem 3(a)")
    print(f"  d = {d} A, a = 4d/sqrt3 = {a:.6f} A")
    print(f"  primitive-cell volume a^3/4 = {a**3 / 4:.6f} A^3")
    print(f"  spatial bands = 2 sites x 5 orbitals = 10")
    print(f"  valence electrons per cell = 2 x 4 = 8 -> occupied spatial bands = 4")


    # Problem 3(b)

    print("\nProblem 3(b)")
    print("  basis order: {A: s, px, py, pz, s*; B: s, px, py, pz, s*}")
    print(f"  {'':>10} {'eta':>8} {'V (eV)':>12}")
    for key in ETA:
        print(f"  {key:>10} {ETA[key]:>8.2f} {V[key]:>12.6f}")
    print(f"  {'s*p':>10} {'fit':>8} {Vsstar_p:>12.6f}")
    np.set_printoptions(precision=5, suppress=True, linewidth=130)
    print("  h5(u_1), u_1 = (1,1,1)/sqrt3, rows = A (s,px,py,pz,s*), cols = B (s,px,py,pz,s*):")
    print(T_BONDS[0])

    rng = np.random.default_rng(0)
    k_rand = rng.uniform(-1, 1, size=(1000, 3))
    print(f"  1000 random k: max|H - H^dag| = {max(hermiticity_dev(H_of_k(k)) for k in k_rand):.3e}")

    print(f"  tetrahedral sums: sum_l u_l = {np.round(UNITS.sum(axis=0), 12)}, "
          f"max|sum_l u_l u_l^T - (4/3) I| = {np.max(np.abs(UNITS.T @ UNITS - 4 / 3 * np.eye(3))):.2e}")
    T0 = T_of_k([0, 0, 0])
    print("  T(Gamma):")
    print(T0.real)
    P_G = (4 / 3) * (Vpps + 2 * Vppp)
    E_G_ana = np.sort([eps_s + 4 * Vss, eps_s - 4 * Vss] + [eps_p + P_G] * 3 + [eps_p - P_G] * 3 + [eps_sstar] * 2)
    E_G_num = np.linalg.eigvalsh(H_of_k([0, 0, 0]))
    print(f"  analytic Gamma: eps_s -/+ 4|Vss| = {eps_s + 4 * Vss:.6f}, {eps_s - 4 * Vss:.6f}; "
          f"eps_p -/+ (4/3)|Vpps + 2Vppp| = {eps_p - abs(P_G):.6f} (x3), {eps_p + abs(P_G):.6f} (x3); "
          f"eps_s* = {eps_sstar:.6f} (x2)")
    print(f"  {'':>10} " + " ".join(f"{'E' + str(n + 1):>10}" for n in range(10)))
    print(f"  {'eigvalsh':>10} " + " ".join(f"{e:>10.6f}" for e in E_G_num))
    print(f"  {'analytic':>10} " + " ".join(f"{e:>10.6f}" for e in E_G_ana))
    print(f"  max|difference| = {np.max(np.abs(E_G_num - E_G_ana)):.3e} eV")

    # Problem 3(c)

    s_grid = np.linspace(0, 1, 401)
    bands = np.array([np.linalg.eigvalsh(H_of_k([s, 0, 0])) for s in s_grid])
    E_ref = bands[0, 3]
    i_min = int(np.argmin(bands[:, 4]))
    res = minimize_scalar(lambda s: band(4, s), bounds=(s_grid[max(i_min - 1, 0)], s_grid[min(i_min + 1, 400)]),
                          method="bounded", options={"xatol": 1e-10})
    s_min, E5_min = res.x, res.fun
    print("\nProblem 3(c)")
    print(f"  path k = (2pi/a)(s, 0, 0), {len(s_grid)} points; reference E4(Gamma) = {E_ref:.6f} eV")
    print(f"  max|H - H^dag| along path = {max(hermiticity_dev(H_of_k([s, 0, 0])) for s in s_grid):.3e}")
    print(f"  grid minimum of band 5: s = {s_grid[i_min]:.4f}, E5 - E4(Gamma) = {bands[i_min, 4] - E_ref:.6f} eV")
    print(f"  bounded minimization:   s_min = {s_min:.6f}, |k| = {s_min * 2 * np.pi / a:.6f} A^-1, "
          f"E5 - E4(Gamma) = {E5_min - E_ref:.6f} eV")
    print(f"  max of band 4 on path = {bands[:, 3].max() - E_ref:.3e} eV at s = {s_grid[np.argmax(bands[:, 3])]:.4f}")
    print(f"  Gamma-to-Delta gap = {E5_min - E_ref:.6f} eV")
    print(f"  direct Gamma gap E5(Gamma) - E4(Gamma) = {bands[0, 4] - E_ref:.6f} eV")
    print(f"  E5 at X (s = 1) = {bands[-1, 4] - E_ref:.6f} eV")
    for name, s in [("Gamma", 0.0), ("s_min", s_min), ("X", 1.0)]:
        E, vec = np.linalg.eigh(H_of_k([s, 0, 0]))
        w = np.abs(vec[:, 4]) ** 2
        print(f"  band 5 at {name:>6}: s weight {w[0] + w[5]:.4f}, p weight {np.sum(w[[1, 2, 3, 6, 7, 8]]):.4f}, "
              f"s* weight {w[4] + w[9]:.4f}")

    # plot
    fig, ax = plt.subplots(figsize=(7, 6))
    for n in range(10):
        ax.plot(s_grid, bands[:, n] - E_ref, color="tab:blue" if n < 4 else "tab:red", lw=1.4,
                label=("occupied (bands 1-4)" if n == 0 else "empty (bands 5-10)" if n == 4 else None))
    ax.axhspan(0, E5_min - E_ref, color="gold", alpha=0.3, label=f"path gap = {E5_min - E_ref:.3f} eV")
    ax.plot(s_min, E5_min - E_ref, "o", color="tab:red", mec="k", ms=6, label=f"band-5 minimum, s = {s_min:.4f}")
    ax.plot(0, 0, "o", color="tab:blue", mec="k", ms=6)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$\Gamma$", "0.25", "0.5", "0.75", "X"])
    ax.set_xlabel(r"$\mathbf{k} = (2\pi/a)(s, 0, 0)$")
    ax.set_ylabel(r"$E - E_4(\Gamma)$ (eV)")
    ax.set_title("Si, ten-orbital Harrison sp$^3$s$^*$ model, $\\Gamma$-X")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_png_600dpi(fig, "problem3_bands.png")


    # Problem 3(d)


    H10 = H_of_k([0, 0, 0])
    H20 = np.kron(H10, np.eye(2)) + H_SO()
    E20 = np.linalg.eigvalsh(H20)
    print("\nProblem 3(d)")
    print(f"  lambda = 0.044/1.5 = {lam:.6f} eV; spinful basis = kron(10 orbitals, (up, down))")
    comm = max(np.max(np.abs(L_VEC[i] @ L_VEC[j] - L_VEC[j] @ L_VEC[i] - 1j * L_VEC[k]))
               for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)])
    print(f"  max|[L_i, L_j] - i L_k| = {comm:.3e}")
    LS = sum(np.kron(l, s) for l, s in zip(L_VEC, S_VEC))
    print(f"  eig(L.sigma) on one p shell: {np.round(np.linalg.eigvalsh(LS), 10)}")
    print(f"  max|H20 - H20^dag| = {hermiticity_dev(H20):.3e}")
    print(f"  {'E (eV)':>12} {'E - E4(Gamma,noSO)':>20} {'degeneracy':>11}")
    for e, n in degenerate_groups(E20):
        print(f"  {e:>12.6f} {e - E_ref:>20.6f} {n:>11d}")
    E_top = E20[4:8]
    E_so = E20[2:4]
    print(f"  valence-edge quartet (states 5-8): spread {np.ptp(E_top):.2e} eV, shift from E4 = {np.mean(E_top) - E_ref:+.6f} eV "
          f"(+lambda/2 = {lam / 2:+.6f})")
    print(f"  split-off doublet (states 3-4): spread {np.ptp(E_so):.2e} eV, shift from E4 = {np.mean(E_so) - E_ref:+.6f} eV "
          f"(-lambda = {-lam:+.6f})")
    print(f"  valence-edge splitting = {np.mean(E_top) - np.mean(E_so):.6f} eV (3 lambda/2 = {1.5 * lam:.6f} eV)")
    print(f"  direct Gamma gap with SOC = {E20[8] - E20[7]:.6f} eV")
