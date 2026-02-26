import numpy as np
from nodes_panels import Node, Panel

def parse_dat(filepath):
    """
    Handles two common Selig formats:
      Format A (c141a): two separate blocks, upper then lower, split by blank line
      Format B (NACA 0021): single continuous loop TE→LE→TE, upper then lower
    Returns x, y_upper, y_lower as numpy arrays.
    """
    coords = []
    for line in open(filepath):
        line = line.strip()
        if not line: continue
        try:
            v = [float(x) for x in line.split()]
            if len(v) == 2 and 0.0 <= v[0] <= 1.0:
                coords.append(v)
        except ValueError:
            continue

    coords = np.array(coords)

    # check which format by looking for a blank-line split
    # Format A: re-parse with block splitting
    blocks, cur = [], []
    for line in open(filepath):
        line = line.strip()
        if not line:
            if cur: blocks.append(cur); cur = []
            continue
        try:
            v = [float(x) for x in line.split()]
            if len(v) == 2 and 0.0 <= v[0] <= 1.0:
                cur.append(v)
        except ValueError:
            continue
    if cur: blocks.append(cur)

    if len(blocks) == 2:
        # Format A — two separate blocks
        u, l = np.array(blocks[0]), np.array(blocks[1])
        return u[:,0], u[:,1], l[:,1]

    # Format B — single loop, find the LE (x=0 or minimum x) as the split point
    idx_le = int(np.argmin(coords[:,0]))
    upper  = coords[:idx_le+1]           # TE → LE  (reverse so LE→TE)
    lower  = coords[idx_le:]             # LE → TE

    upper = upper[::-1]                  # now both go LE → TE

    # interpolate lower onto upper x stations
    x_out  = upper[:,0]
    yl_out = np.interp(x_out, lower[:,0], lower[:,1])

    return x_out, upper[:,1], yl_out

def build_panels(x, z_camber, z_offset=0.0):
    nodes = [Node(x[i], z_camber[i] + z_offset) for i in range(len(x))]
    return [Panel(nodes[i], nodes[i+1]) for i in range(len(nodes)-1)]

class Airfoil:
    def __init__(self, dat_file, z_offset=0.0):
        self.x, self.yu, self.yl = parse_dat(dat_file)
        zc           = 0.5 * (self.yu + self.yl)
        self.panels  = build_panels(self.x, zc, z_offset)
        self.c       = self.x[-1] - self.x[0]

    def image(self, h):
        x, yu, yl  = self.x, self.yu, self.yl
        zc_image   = -(0.5 * (yu + yl)) - h
        nodes      = [Node(x[i], zc_image[i]) for i in range(len(x))]
        img        = object.__new__(Airfoil)
        img.panels = [Panel(nodes[i], nodes[i+1]) for i in range(len(nodes)-1)]
        img.c      = self.c
        return img