import numpy as np
import matplotlib.pyplot as plt
from plots import geometry, cl_vs_alpha, cp_vs_xc

DAT         = 'c141a.dat'
ALPHA_RANGE = np.linspace(-6, 16, 45)
HC_VALUES   = [0.1, 0.25, 0.5, 1.0, 2.0, np.inf]
CP_ALPHAS   = [-4, 0, 4, 8, 12]
VINF        = 1.0

geometry(DAT)
cl_vs_alpha(DAT, HC_VALUES, ALPHA_RANGE, VINF)
cp_vs_xc(DAT, HC_VALUES, CP_ALPHAS, VINF)
plt.show()
