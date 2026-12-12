
# Problem 4

import numpy as np
from itertools import product
from scipy.optimize import minimize_scalar
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# units: g and kappa in 2 pi / a, a in Angstrom, form factors in Ry, energies in eV

RY = 13.605693122994                 # eV
HBAR2_2M = 7.619964 / 2              # eV Angstrom^2

A_SI = 5.43
VS_SI = {3: -0.21, 8: 0.04, 11: 0.08}
CUTOFFS = [11, 19, 27]
V0 = 2.30                            # eV

TAU = np.array([1, 1, 1]) / 8

# fcc reciprocal lattice (from Homework4/problem3.py)

NMAX = 7
G_ALL = np.array([g for g in product(range(-NMAX, NMAX + 1), repeat=3)
                  if len({x % 2 for x in g}) == 1])

# 600 DPI save

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


# Problem 4(a)-(c)


# from Homework4/problem3.py
def phase(G):
    """structure-factor phase g.tau"""
    return 2 * np.pi * np.asarray(G) @ TAU


# from Homework4/problem3.py
def form_factor_arrays(VS, V0=0.0, qmax=400):
    """form factors in eV, indexed by |g|^2"""
    vs = np.zeros(qmax)
    for q2, v in VS.items():
        vs[q2] = v * RY
    vs[0] = V0
    return vs


def basis(gc):
    """fixed plane-wave basis, all g with |g|^2 <= gc"""
    return G_ALL[np.sum(G_ALL**2, axis=1) <= gc]


# from Homework4/problem3.py
def H_epm(kappa, a, vs, gs):
    """plane-wave Hamiltonian: kinetic energy on the diagonal, pseudopotential off it"""
    kappa = np.asarray(kappa, dtype=float)
    dG = gs[:, None, :] - gs[None, :, :]
    q2 = np.sum(dG**2, axis=-1)
    H = vs[q2] * np.cos(phase(dG))
    H[np.diag_indices_from(H)] += HBAR2_2M * (2 * np.pi / a) ** 2 * np.sum((gs + kappa) ** 2, axis=1)
    return H


def hermiticity_dev(H):
    return np.max(np.abs(H - H.conj().T))


def band(n, s, vs, gs):
    return np.linalg.eigvalsh(H_epm([s, 0, 0], A_SI, vs, gs))[n]


if __name__ == "__main__":
    vs = form_factor_arrays(VS_SI)
    print("units: g, kappa in 2pi/a; energies in eV; 1 Ry = 13.605693122994 eV; hbar^2/2m = B/2")
    print(f"a = {A_SI} A, (2pi/a)^2 hbar^2/2m = {HBAR2_2M * (2 * np.pi / A_SI) ** 2:.6f} eV")


    # Problem 4(a)


    q2_all = np.sum(G_ALL**2, axis=1)
    print("\nProblem 4(a)")
    print(f"  {'shell |g|^2':>12} {'# vectors':>10} {'max|cos(g.tau)|':>16} {'V^S (Ry)':>9}")
    for q2 in sorted(set(q2_all[q2_all <= 12])):
        sel = G_ALL[q2_all == q2]
        print(f"  {q2:>12d} {len(sel):>10d} {np.max(np.abs(np.cos(phase(sel)))):>16.3e} {VS_SI.get(q2, 0.0):>9.2f}")

 
    # Problem 4(b)

    s_grid = np.linspace(0, 1, 201)
    print("\nProblem 4(b)")
    print(f"  path k = (2pi/a)(s, 0, 0), {len(s_grid)} points; reference E4(Gamma) for each basis")
    results = {}
    for gc in CUTOFFS:
        gs = basis(gc)
        shells = sorted(int(x) for x in set(np.sum(gs**2, axis=1)))
        bands = np.array([np.linalg.eigvalsh(H_epm([s, 0, 0], A_SI, vs, gs))[:8] for s in s_grid])
        herm = max(hermiticity_dev(H_epm([s, 0, 0], A_SI, vs, gs)) for s in s_grid[::20])
        E_ref = bands[0, 3]
        i_min = int(np.argmin(bands[:, 4]))
        res = minimize_scalar(lambda s: band(4, s, vs, gs),
                              bounds=(s_grid[max(i_min - 1, 0)], s_grid[min(i_min + 1, len(s_grid) - 1)]),
                              method="bounded", options={"xatol": 1e-10})
        results[gc] = dict(n=len(gs), bands=bands, E_ref=E_ref, s_min=res.x, gap=res.fun - E_ref,
                           direct=bands[0, 4] - E_ref, vbm=bands[:, 3].max() - E_ref)
        print(f"  gc = {gc}: basis size {len(gs)}, shells {shells}, max|H - H^dag| = {herm:.2e}")
    print(f"  {'gc':>4} {'N_pw':>5} {'E4(Gamma) (eV)':>15} {'max E4 on path':>15} {'s_min':>9} "
          f"{'path gap (eV)':>14} {'direct Gamma (eV)':>18}")
    for gc, r in results.items():
        print(f"  {gc:>4} {r['n']:>5} {r['E_ref']:>15.6f} {r['vbm']:>15.2e} {r['s_min']:>9.5f} "
              f"{r['gap']:>14.6f} {r['direct']:>18.6f}")

    # plot
    fig, ax = plt.subplots(figsize=(7, 6))
    styles = {11: ("tab:green", ":"), 19: ("tab:orange", "--"), 27: ("tab:blue", "-")}
    for gc, r in results.items():
        col, ls = styles[gc]
        for n in range(8):
            ax.plot(s_grid, r["bands"][:, n] - r["E_ref"], color=col, ls=ls, lw=1.2,
                    label=f"$|g|^2 \\leq {gc}$ (N = {r['n']}), gap {r['gap']:.3f} eV" if n == 0 else None)
        ax.plot(r["s_min"], r["gap"], "o", color=col, mec="k", ms=5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$\Gamma$", "0.25", "0.5", "0.75", "X"])
    ax.set_xlabel(r"$\mathbf{k} = (2\pi/a)(s, 0, 0)$")
    ax.set_ylabel(r"$E - E_4(\Gamma)$ (eV)")
    ax.set_title("Si local EPM, lowest eight bands, three fixed bases")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_png_600dpi(fig, "problem4_bands_cutoffs.png")

    # Problem 4(c)


    k_gen = np.array([0.31, -0.17, 0.52])
    gs = basis(27)
    H0 = H_epm(k_gen, A_SI, vs, gs)
    H1 = H_epm(k_gen, A_SI, form_factor_arrays(VS_SI, V0=V0), gs)
    E0, U0 = np.linalg.eigh(H0)
    E1, U1 = np.linalg.eigh(H1)
    print("\nProblem 4(c)")
    print(f"  kappa = {k_gen}, gc = 27, N = {len(gs)}; V0 = {V0} eV")
    print(f"  max|(H1 - H0) - V0 I| = {np.max(np.abs(H1 - H0 - V0 * np.eye(len(gs)))):.3e}")
    print(f"  max|E1 - E0 - V0| = {np.max(np.abs(E1 - E0 - V0)):.3e} eV")
    print(f"  max|differences of adjacent levels, shifted - original| = {np.max(np.abs(np.diff(E1) - np.diff(E0))):.3e} eV")
    print(f"  residual max_n |H1 u0_n - (E0_n + V0) u0_n| = "
          f"{np.max(np.linalg.norm(H1 @ U0 - U0 * (E0 + V0), axis=0)):.3e} eV")
    overlap = np.abs(np.sum(U0[:, :8].conj() * U1[:, :8], axis=0))
    print(f"  |<u0_n|u1_n>| for n = 1..8: " + " ".join(f"{x:.12f}" for x in overlap))
    print(f"  E1..E4 original: " + " ".join(f"{e:.6f}" for e in E0[:4]))
    print(f"  E1..E4 shifted : " + " ".join(f"{e:.6f}" for e in E1[:4]))

    
    # Problem 4(d)


    print("\nProblem 4(d)")
    print(f"  {'cutoffs':>9} {'d(path gap)':>12} {'d(direct)':>11} {'d(s_min)':>10} {'max|dE_n| on path, n=1..8 (eV)':>32}")
    for g1, g2 in [(11, 19), (19, 27)]:
        r1, r2 = results[g1], results[g2]
        dE = np.max(np.abs((r2["bands"] - r2["E_ref"]) - (r1["bands"] - r1["E_ref"])), axis=0)
        print(f"  {f'{g1}->{g2}':>9} {r2['gap'] - r1['gap']:>+12.6f} {r2['direct'] - r1['direct']:>+11.6f} "
              f"{r2['s_min'] - r1['s_min']:>+10.5f}   " + " ".join(f"{x:.3f}" for x in dE))
    print(f"  absolute E4(Gamma) change: 11->19 {results[19]['E_ref'] - results[11]['E_ref']:+.6f} eV, "
          f"19->27 {results[27]['E_ref'] - results[19]['E_ref']:+.6f} eV")
