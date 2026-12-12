
# Problem 1

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# parameters (Angstrom, eV)

d_CC = 1.54
d_CH = 1.09
eps_s, eps_p, eps_H = -19.38, -11.07, -13.60
hbar2_over_me = 7.619964                       # eV Angstrom^2
N_C, N_H = 6, 12

# basis order: C0 (s, px, py, pz), ..., C5 (...), then H0+, H0-, ..., H5+, H5-

C_IDX = [list(range(4 * j, 4 * j + 4)) for j in range(N_C)]
H_IDX = [[4 * N_C + 2 * j, 4 * N_C + 2 * j + 1] for j in range(N_C)]
DIM = 4 * N_C + N_H
BASIS = [f"C{j} {o}" for j in range(N_C) for o in ("s", "px", "py", "pz")] + \
        [f"H{j}{s}" for j in range(N_C) for s in ("+", "-")]

# 600 DPI save

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


# Problem 1(b)

# from Homework2/problem4.py
def harrison_integrals(d, hbar2_over_me):
    """Harrison hoppings V = eta hbar^2/(m d^2) for a bond of length d"""
    prefac = hbar2_over_me / d**2
    Vssσ = -1.40 * prefac
    Vspσ = +1.84 * prefac
    Vppσ = +3.24 * prefac
    Vppπ = -0.81 * prefac
    return Vssσ, Vspσ, Vppσ, Vppπ


# from Homework2/problem4.py
def build_H12(R, hbar2_over_me):
    """4x4 (s, px, py, pz) hopping block for bond vector R"""
    R =np.asarray(R, dtype=float)
    d = np.linalg.norm(R)
    Rhat = R / d
    Vssσ, Vspσ, Vppσ, Vppπ = harrison_integrals(d, hbar2_over_me)

    H12 = np.empty((4, 4))
    H12[0, 0] = Vssσ
    H12[0, 1:] = Vspσ * Rhat
    H12[1:, 0] = -Vspσ * Rhat
    H12[1:, 1:] = Vppπ * np.eye(3) + (Vppσ - Vppπ) * np.outer(Rhat, Rhat)
    return H12


def chair_geometry():
    """carbon positions (6, 3) and hydrogen positions (6, 2, 3) for the chair"""
    th = np.arange(N_C) * np.pi / 3
    r = 2 * np.sqrt(2) / 3 * d_CC
    C = np.column_stack([r * np.cos(th), r * np.sin(th), d_CC / 6 * (-1.0) ** np.arange(N_C)])
    H = np.zeros((N_C, 2, 3))
    for j in range(N_C):
        b_m = (C[(j - 1) % N_C] - C[j]) / d_CC
        b_p = (C[(j + 1) % N_C] - C[j]) / d_CC
        n = np.cross(b_m, b_p)
        n /= np.linalg.norm(n)
        for i, sgn in enumerate((+1, -1)):
            h = -(b_m + b_p) / 2 + sgn * np.sqrt(2 / 3) * n
            H[j, i] = C[j] + d_CH * h
    return C, H


def full_hamiltonian(C, H):
    """36x36 Hamiltonian: on-site energies plus C-C and C-H bond blocks"""
    Hm = np.zeros((DIM, DIM))
    for j in range(N_C):
        Hm[np.ix_(C_IDX[j], C_IDX[j])] = np.diag([eps_s, eps_p, eps_p, eps_p])
        for i in range(2):
            Hm[H_IDX[j][i], H_IDX[j][i]] = eps_H

    # C-C bonds
    for j in range(N_C):
        jn = (j + 1) % N_C
        blk = build_H12(C[jn] - C[j], hbar2_over_me)
        Hm[np.ix_(C_IDX[j], C_IDX[jn])] = blk
        Hm[np.ix_(C_IDX[jn], C_IDX[j])] = blk.T

    # C-H bonds
    for j in range(N_C):
        for i in range(2):
            blk = build_H12(H[j, i] - C[j], hbar2_over_me)
            col = blk[:, 0]
            Hm[C_IDX[j], H_IDX[j][i]] = col
            Hm[H_IDX[j][i], C_IDX[j]] = col
    return Hm


def bond_checks(C, H):
    """C-C lengths, C-H lengths, and bond-angle cosines at each carbon"""
    cc = [np.linalg.norm(C[(j + 1) % N_C] - C[j]) for j in range(N_C)]
    ch = [np.linalg.norm(H[j, i] - C[j]) for j in range(N_C) for i in range(2)]
    cosines = []
    for j in range(N_C):
        bonds = [C[(j - 1) % N_C] - C[j], C[(j + 1) % N_C] - C[j], H[j, 0] - C[j], H[j, 1] - C[j]]
        bonds = [b / np.linalg.norm(b) for b in bonds]
        cosines += [bonds[p] @ bonds[q] for p in range(4) for q in range(p + 1, 4)]
    return np.array(cc), np.array(ch), np.array(cosines)


if __name__ == "__main__":

    # Problem 1(a)

    n_electrons = 4 * N_C + 1 * N_H
    n_occ = n_electrons // 2
    print("Problem 1(a)")
    print("  basis order: C0(s,px,py,pz), ..., C5(s,px,py,pz), H0+, H0-, H1+, H1-, ..., H5+, H5-")
    print(f"  Hamiltonian dimension = 6 x 4 + 12 x 1 = {DIM}")
    print(f"  valence electrons = 6 x 4 (C) + 12 x 1 (H) = {n_electrons}")
    print(f"  occupied spatial orbitals (2 electrons each) = {n_occ}")

    # Problem 1(b)

    C, H = chair_geometry()
    Hm = full_hamiltonian(C, H)
    print("\nProblem 1(b)")
    print("  Harrison hoppings, V = eta hbar^2/(m d^2), eta = (-1.40, 1.84, 3.24, -0.81)")
    print(f"  {'bond':>5} {'d (A)':>7} {'Vss_sig':>10} {'Vsp_sig':>10} {'Vpp_sig':>10} {'Vpp_pi':>10}")
    for lab, d in [("C-C", d_CC), ("C-H", d_CH)]:
        print(f"  {lab:>5} {d:>7.3f} " + " ".join(f"{v:>10.5f}" for v in harrison_integrals(d, hbar2_over_me)))

    np.set_printoptions(precision=5, suppress=True, linewidth=120)
    print("  on-site block, carbon (s, px, py, pz):")
    print(Hm[np.ix_(C_IDX[0], C_IDX[0])])
    print(f"  on-site, hydrogen: {eps_H} eV")
    print("  C0 -> C1 bond block, rows = C0 (s,px,py,pz), cols = C1 (s,px,py,pz):")
    print(Hm[np.ix_(C_IDX[0], C_IDX[1])])
    print("  C0 -> H0+ and C0 -> H0- columns, rows = C0 (s,px,py,pz):")
    print(Hm[np.ix_(C_IDX[0], H_IDX[0])])
    sp_dot = [Hm[C_IDX[j][1:], H_IDX[j][i]] @ (H[j, i] - C[j]) / d_CH for j in range(N_C) for i in range(2)]
    print(f"  (C p column) . (unit C->H) for all 12 C-H bonds: min = {min(sp_dot):.5f}, max = {max(sp_dot):.5f} "
          f"(= -Vsp_sig(C-H) = {-harrison_integrals(d_CH, hbar2_over_me)[1]:.5f})")
    print(f"  max|H - H^T| = {np.max(np.abs(Hm - Hm.T)):.3e}")
    n_bond_blocks = sum(1 for p in range(N_C) for q in range(N_C) if p < q and np.any(Hm[np.ix_(C_IDX[p], C_IDX[q])]))
    n_HH = np.count_nonzero(Hm[4 * N_C:, 4 * N_C:] - np.diag(np.diag(Hm[4 * N_C:, 4 * N_C:])))
    print(f"  nonzero C-C blocks = {n_bond_blocks} (expect 6), nonzero H-H elements = {n_HH} (expect 0)")

    cc, ch, cosines = bond_checks(C, H)
    print(f"  C-C lengths: min {cc.min():.10f}, max {cc.max():.10f} A (spec {d_CC})")
    print(f"  C-H lengths: min {ch.min():.10f}, max {ch.max():.10f} A (spec {d_CH})")
    print(f"  bond-angle cosines at all 6 C (36 pairs): min {cosines.min():.10f}, max {cosines.max():.10f} "
          f"(tetrahedral -1/3 = {-1 / 3:.10f})")
    print(f"  bond angle = {np.degrees(np.arccos(cosines.mean())):.4f} deg")

    # Problem 1(c)

    E, vecs = eigh(Hm)
    occ = np.array([2.0] * n_occ + [0.0] * (DIM - n_occ))
    E_homo, E_lumo = E[n_occ - 1], E[n_occ]
    print("\nProblem 1(c)")
    print(f"  {'n':>3} {'E (eV)':>11} {'occ':>4}   {'C s':>6} {'C p':>6} {'H s':>6}")
    for n in range(DIM):
        w = vecs[:, n] ** 2
        ws = sum(w[C_IDX[j][0]] for j in range(N_C))
        wH = np.sum(w[4 * N_C:])
        print(f"  {n + 1:>3} {E[n]:>11.5f} {occ[n]:>4.0f}   {ws:>6.3f} {1 - ws - wH:>6.3f} {wH:>6.3f}")
    print(f"  HOMO (orbital {n_occ}) = {E_homo:.5f} eV")
    print(f"  LUMO (orbital {n_occ + 1}) = {E_lumo:.5f} eV")
    print(f"  HOMO-LUMO one-electron separation = {E_lumo - E_homo:.5f} eV")
    print(f"  sum of eigenvalues = {E.sum():.10f} eV, trace(H) = {np.trace(Hm):.10f} eV, "
          f"6(eps_s + 3 eps_p) + 12 eps_H = {6 * (eps_s + 3 * eps_p) + 12 * eps_H:.10f} eV")
    print(f"  |sum - trace| = {abs(E.sum() - np.trace(Hm)):.3e} eV")
    print(f"  occupied one-electron sum 2 sum_occ E_n = {2 * E[:n_occ].sum():.5f} eV")

    # plot
    fig, ax = plt.subplots(figsize=(6, 7))
    groups, start = [], 0
    for i in range(1, DIM + 1):
        if i == DIM or E[i] - E[i - 1] > 1e-6:
            groups.append((E[start], i - start, start < n_occ))
            start = i
    y_prev = -np.inf
    for e, g, is_occ in groups:
        xs = np.linspace(-0.4, 0.4, g + 1)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            ax.hlines(e, x0 + 0.02, x1 - 0.02, color="tab:blue" if is_occ else "tab:red", lw=2)
        y_txt = max(e, y_prev + 0.75)
        y_prev = y_txt
        ax.plot([0.41, 0.45], [e, y_txt], color="gray", lw=0.4)
        ax.text(0.47, y_txt, f"{e:.2f} (x{g})", va="center", fontsize=7)
    ax.annotate("", xy=(-0.55, E_lumo), xytext=(-0.55, E_homo), arrowprops=dict(arrowstyle="<->"))
    ax.text(-0.6, (E_homo + E_lumo) / 2, f"{E_lumo - E_homo:.3f} eV", ha="right", va="center", fontsize=9)
    ax.plot([], [], color="tab:blue", lw=2, label=f"occupied ({n_occ} orbitals, 2 e$^-$ each)")
    ax.plot([], [], color="tab:red", lw=2, label=f"empty ({DIM - n_occ} orbitals)")
    for e, lab in [(eps_s, r"C $\epsilon_s$"), (eps_p, r"C $\epsilon_p$"), (eps_H, r"H $\epsilon_H$")]:
        ax.axhline(e, color="gray", lw=0.6, ls=":")
        ax.text(-1.15, e, lab, va="bottom", fontsize=7, color="gray")
    ax.set_xlim(-1.2, 1.1)
    ax.set_ylim(-38, 20)
    ax.set_xticks([])
    ax.set_ylabel("one-electron energy (eV, free-atom term-value zero)")
    ax.set_title("C$_6$H$_{12}$ chair, 36-orbital Harrison model")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save_png_600dpi(fig, "problem1_levels.png")

    # Problem 1(d)

    R = Rotation.from_euler("zyx", [37.0, -52.0, 118.0], degrees=True).as_matrix()
    shift = np.array([1.3, -0.7, 2.2])
    C_rot = C @ R.T + shift
    H_rot = H @ R.T + shift
    Hm_rot = full_hamiltonian(C_rot, H_rot)
    E_rot = eigh(Hm_rot, eigvals_only=True)
    print("\nProblem 1(d)")
    print(f"  rotation: Euler zyx = (37, -52, 118) deg, then translation {shift} A; det R = {np.linalg.det(R):.12f}")
    print(f"  max|H_rot - H_rot^T| = {np.max(np.abs(Hm_rot - Hm_rot.T)):.3e}")
    print(f"  max|H_rot - H| (matrix elements do change) = {np.max(np.abs(Hm_rot - Hm)):.5f} eV")
    print(f"  max|E_rot - E| = {np.max(np.abs(E_rot - E)):.3e} eV")
    print(f"  rotated HOMO-LUMO separation = {E_rot[n_occ] - E_rot[n_occ - 1]:.5f} eV")
