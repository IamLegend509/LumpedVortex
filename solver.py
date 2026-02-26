import numpy as np

def _influence(cPt, qPts, normal):
    """Normal induced velocity at cPt from unit vortices at all qPts."""
    d   = cPt - qPts                          # (N,3)
    r2  = d[:,0]**2 + d[:,1]**2
    u   =  0.5/(np.pi*r2) * d[:,1]
    v   = -0.5/(np.pi*r2) * d[:,0]
    return normal[0]*u + normal[1]*v          # (N,)

def solve(real, image, alpha_deg, vInf=1.0):
    """Solve A·Γ = b, assign gamma, return gamma array."""
    Nr    = len(real)
    alpha = np.radians(alpha_deg)
    Vinf  = np.array([vInf*np.cos(alpha), vInf*np.sin(alpha), 0.0])
    qPts  = np.array([p.qPoint for p in real + image])

    # build influence matrix — rows=collocation pts, cols=vortex pts
    infl  = np.array([_influence(p.cPoint, qPts, p.n) for p in real])
    Ni=len(image); A=infl[:,:Nr]-(infl[:,Nr:] if Ni else 0)
    b     = -np.array([p.n @ Vinf for p in real])

    gamma = np.linalg.solve(A, b)
    for i,p in enumerate(real):  p.gamma =  gamma[i]
    for i,p in enumerate(image): p.gamma = -gamma[i]
    return gamma

def cl(panels, gamma, vInf=1.0):
    c = panels[-1].nodes[1].coord[0] - panels[0].nodes[0].coord[0]
    return 2*np.sum(gamma) / (vInf*c)

def cp(real, image, alpha_deg, vInf=1.0):
    """Cp at each panel midpoint."""
    alpha = np.radians(alpha_deg)
    Vi    = np.array([vInf*np.cos(alpha), vInf*np.sin(alpha), 0.0])
    all_p = real + image
    c     = real[-1].nodes[1].coord[0] - real[0].nodes[0].coord[0]
    x0    = real[0].nodes[0].coord[0]
    xc, Cp = [], []
    for pi in real:
        u = v = 0.0
        for pj in all_p:
            if pj is pi: continue
            d   = pi.mPoint - pj.qPoint
            r2  = d[0]**2 + d[1]**2
            if r2 < 1e-14: continue
            f   = pj.gamma * 0.5/(np.pi*r2)
            u  +=  f*d[1];  v += -f*d[0]
        V2 = (Vi[0]+u)**2 + (Vi[1]+v)**2
        Cp.append(1 - V2/vInf**2)
        xc.append((pi.mPoint[0]-x0)/c)
    return np.array(xc), np.array(Cp)
