"""Exact transfer matrix for the 2D Ising model on a cylinder of circumference Lc.

Used for the flux variables of the toric code with a ferromagnetic coupling K
between neighbouring plaquette operators.  Writes

  strip.out    the numbers quoted in the text,
  figdata.tex  TikZ paths for the two panels of the figure.
"""
import numpy as np

Lc = 10
N = 2 ** Lc
bits = ((np.arange(N)[:, None] >> np.arange(Lc)[None, :]) & 1)
s = 1 - 2 * bits                      # spins +-1, shape (N, Lc)
intra = (s * np.roll(s, -1, axis=1)).sum(axis=1)   # sum of s_y s_{y+1} around the column

def transfer(bK):
    v1 = np.exp(bK * intra)
    half = np.sqrt(v1)
    a, b = np.exp(bK), np.exp(-bK)
    m2 = np.array([[a, b], [b, a]])
    v2 = np.array([[1.0]])
    for _ in range(Lc):
        v2 = np.kron(v2, m2)           # bit order is irrelevant for a product over all sites
    # kron ordering: site 0 is the most significant factor; re-index to match `bits`
    perm = np.zeros(N, dtype=np.int64)
    for i in range(N):
        j = 0
        for y in range(Lc):
            j |= ((i >> y) & 1) << (Lc - 1 - y)
        perm[i] = j
    v2 = v2[np.ix_(perm, perm)]
    return half[:, None] * v2 * half[None, :]

def corr(bK, rmax):
    T = transfer(bK)
    w, U = np.linalg.eigh(T)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    s0 = s[:, 0].astype(float)
    amp = (U.T @ (s0 * U[:, 0])) ** 2          # |<n| S |0>|^2
    ratio = w / w[0]
    return np.array([(amp * ratio ** r).sum() for r in range(rmax + 1)]), ratio

def onsager(bK):
    x = np.sinh(2 * bK)
    return np.where(x > 1, (1 - x ** -4.0) ** 0.125, 0.0)

bKc = 0.5 * np.log(1 + np.sqrt(2))
rmax = 24
vals = [0.30, 0.44, 0.60]
out = []
out.append("critical coupling beta K_c = %.6f" % bKc)
curves = {}
for bK in vals:
    C, ratio = corr(bK, rmax)
    curves[bK] = C
    out.append("beta K = %.2f: C(0)=%.6f C(1)=%.6f C(4)=%.6f C(8)=%.6f C(16)=%.6f C(24)=%.6f ; second ratio %.6f ; Onsager m*^2 = %.6f"
               % (bK, C[0], C[1], C[4], C[8], C[16], C[24], ratio[1], float(onsager(bK)) ** 2))
open("strip.out", "w").write("\n".join(out) + "\n")
print("\n".join(out))

# TikZ: panel (a) Onsager curve, panel (b) correlation curves
def tikz_path(pts, style):
    return "\\draw[%s] " % style + " -- ".join("(%.4f,%.4f)" % p for p in pts) + ";\n"

fig = []
# panel (a): x in [0.30, 0.80] -> [0, 5] cm ; y in [0,1] -> [0, 3.2] cm
xa = lambda b: (b - 0.30) / 0.50 * 5.0
ya = lambda m: m * 3.2
bs = np.linspace(0.30, 0.80, 401)
m = onsager(bs)
pts = [(xa(b), ya(v)) for b, v in zip(bs, m)]
fig.append("% panel (a)\n")
fig.append(tikz_path(pts, "thick"))
# panel (b): x r in [0,24] -> [0, 5] cm; y C in [0,1] -> [0,3.2] cm
xb = lambda r: r / 24.0 * 5.0
yb = lambda c: c * 3.2
styles = {0.30: "thick,dashed", 0.44: "thick,dotted", 0.60: "thick"}
fig.append("% panel (b)\n")
for bK in vals:
    pts = [(xb(r), yb(curves[bK][r])) for r in range(rmax + 1)]
    fig.append(tikz_path(pts, styles[bK]))
cut = fig.index("% panel (b)\n"); open("figa.tex", "w").write("".join(fig[:cut])); open("figb.tex", "w").write("".join(fig[cut:]))
print("wrote figa.tex and figb.tex")
