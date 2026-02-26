import numpy as np

class Node:
    def __init__(self, x, z):
        self.coord = np.array([x, z, 0.0])

class Panel:
    def __init__(self, n0, n1):
        self.nodes = [n0, n1]
        self.gamma = 0.0
        t          = n1.coord - n0.coord
        self.len   = np.linalg.norm(t)
        self.t     = t / self.len
        self.n     = np.cross([0,0,1], self.t)
        self.qPoint = n0.coord + 0.25 * t
        self.cPoint = n0.coord + 0.75 * t
        self.mPoint = n0.coord + 0.50 * t
