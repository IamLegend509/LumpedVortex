import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from airfoil import Airfoil
from solver  import solve, cl, cp

cmap = cm.plasma
norm = plt.Normalize(vmin=0.1, vmax=2.0)

def _style(hc):
    if np.isinf(hc): return 'black', '--', 2.5
    return cmap(1 - norm(hc)), '-', 1.8

def _label(hc):
    return '∞ (OGE)' if np.isinf(hc) else f'h/c={hc}'

def _colorbar(ax):
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax).set_label('h/c')

def _setup(dat, hc_values, alpha, vinf):
    """Solve for all h/c at a given alpha, return list of (hc, real, img, gamma)."""
    results = []
    for hc in hc_values:
        h    = 0.0 if np.isinf(hc) else float(hc)
        real = Airfoil(dat, z_offset=h)
        img  = real.image(h).panels if not np.isinf(hc) else []
        g    = solve(real.panels, img, alpha, vinf)
        results.append((hc, real, img, g))
    return results

def geometry(dat):
    from airfoil import parse_dat
    x, yu, yl = parse_dat(dat)
    fig, ax   = plt.subplots(figsize=(10, 4))
    ax.fill_between(x, yu, yl, alpha=0.2, color='steelblue')
    ax.plot(x, yu, 'b-',  lw=1.8, label='Upper')
    ax.plot(x, yl, 'b--', lw=1.8, label='Lower')
    ax.plot(x, 0.5*(yu+yl), 'r-', lw=2, label='Camber')
    ax.set_aspect('equal'); ax.set_xlabel('x/c'); ax.set_ylabel('z/c')
    ax.set_title('C-141 BL0 Geometry')
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()

def cl_vs_alpha(dat, hc_values, alpha_range, vinf):
    fig, ax = plt.subplots(figsize=(8, 6))
    for hc in hc_values:
        h      = 0.0 if np.isinf(hc) else float(hc)
        real   = Airfoil(dat, z_offset=h)
        img    = real.image(h).panels if not np.isinf(hc) else []
        Cl_arr = [cl(real.panels, solve(real.panels, img, a, vinf), vinf)
                  for a in alpha_range]
        c, ls, lw = _style(hc)
        ax.plot(alpha_range, Cl_arr, color=c, ls=ls, lw=lw, label=_label(hc))
    ax.axhline(0, color='k', lw=0.6, ls=':')
    ax.axvline(0, color='k', lw=0.6, ls=':')
    ax.set_xlabel('α (°)'); ax.set_ylabel('$C_L$')
    ax.set_title('C-141 BL0 — Ground Effect: $C_L$ vs α')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    _colorbar(ax); plt.tight_layout()

def cp_vs_xc(dat, hc_values, cp_alphas, vinf):
    for alpha in cp_alphas:
        fig, ax = plt.subplots(figsize=(8, 5))
        for hc, real, img, _ in _setup(dat, hc_values, alpha, vinf):
            xc, Cp    = cp(real.panels, img, alpha, vinf)
            c, ls, lw = _style(hc)
            ax.plot(xc, Cp, color=c, ls=ls, lw=lw, label=_label(hc))
        ax.invert_yaxis(); ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title(f'C-141 BL0 — $C_p$ vs x/c  |  α={alpha}°')
        ax.set_xlabel('x/c'); ax.set_ylabel('$C_p$')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        _colorbar(ax); plt.tight_layout()
