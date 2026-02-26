import numpy as np
import matplotlib.pyplot as plt
from airfoil import Airfoil
from solver  import solve, cl

# ── Data ─────────────────────────────────────────────────
DAT = 'naca0021.dat'

alpha_xfoil = np.array([-10,-9,-8,-7,-6,-4,-3,-2,-1,0,
                          2, 3, 4, 5, 6, 7, 8, 9,10,
                         11,12,13,14,15], dtype=float)

cl_xfoil = np.array([-1.0388,-0.9193,-0.8299,-0.7376,-0.6383,
                     -0.4307,-0.3245,-0.2165,-0.1088,-0.0000,
                      0.2165, 0.3245, 0.4307, 0.5353, 0.6385,
                      0.7379, 0.8303, 0.9199, 1.0394,
                      1.1648, 1.2051, 1.2460, 1.2994, 1.3446])

# LVM over same alphas
af      = Airfoil(DAT)
cl_lvm  = np.array([cl(af.panels, solve(af.panels, [], a)) for a in alpha_xfoil])
diff    = cl_lvm - cl_xfoil

# thin airfoil theory line
alpha_thin = np.linspace(-10, 15, 100)
cl_thin    = 2 * np.pi * np.radians(alpha_thin)   # NACA 0021 is symmetric → α₀ = 0

# ── Plot 1: Cl comparison ─────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(alpha_thin,  cl_thin,   'k--', lw=1.5,  label='Thin airfoil theory (2π/rad)')
ax.plot(alpha_xfoil, cl_xfoil,  'bs-', lw=2,    ms=5, label='XFOIL (viscous)')
ax.plot(alpha_xfoil, cl_lvm,    'r^-', lw=2,    ms=5, label='LVM (inviscid)')
ax.axhline(0, color='k', lw=0.6, ls=':')
ax.axvline(0, color='k', lw=0.6, ls=':')
ax.set_xlabel('Angle of Attack  α  (°)', fontsize=12)
ax.set_ylabel('Lift Coefficient  $C_L$', fontsize=12)
ax.set_title('NACA 0021 — LVM vs XFOIL vs Thin Airfoil Theory', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('validation_cl.png', dpi=150, bbox_inches='tight')

# ── Plot 2: Difference ────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(alpha_xfoil, diff, width=0.6, color=np.where(diff >= 0, '#d62728', '#1f77b4'),
       alpha=0.8, label='LVM − XFOIL')
ax.axhline(0,  color='k', lw=0.8)
ax.axvline(10, color='gray', lw=1, ls='--', label='Approx. stall onset (α ≈ 10°)')
ax.set_xlabel('Angle of Attack  α  (°)', fontsize=12)
ax.set_ylabel('ΔCL  (LVM − XFOIL)', fontsize=12)
ax.set_title('NACA 0021 — Difference: LVM vs XFOIL', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('validation_diff.png', dpi=150, bbox_inches='tight')
plt.show()
print("Done.")

