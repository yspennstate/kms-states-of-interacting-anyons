"""Second check of the forgetting estimate: a 3x3 box of Z/3 fluxes (class group Z/3, complex characters).

Random nearest-neighbour couplings f_xy(a,b), random fields h_x(a), random beta.
F = indicator that the middle spin is 0. Sigma = the four sites of the opposite colour.
Checks, by exact enumeration of the 3^9 configurations,
  |E[F psi(T)]| <= (1-eta)^4 for both non-trivial characters,
  |P(F | T=g) - P(F)| <= 2*3*rho/(1-3*rho) whenever 3*rho < 1,
with eta = exp(-beta*kappa), kappa the largest single-site oscillation bound."""
import numpy as np

rng = np.random.default_rng(7)
L = 3
n = L * L
q = 3
idx = lambda x, y: x * L + y
bonds = [(idx(x, y), idx(x + dx, y + dy)) for x in range(L) for y in range(L)
         for dx, dy in ((1, 0), (0, 1)) if x + dx < L and y + dy < L]
nb = {i: [] for i in range(n)}
for a, b in bonds:
    nb[a].append(b)
    nb[b].append(a)

confs = np.array(np.meshgrid(*[np.arange(q)] * n, indexing="ij")).reshape(n, -1)   # n x 3^n
T = confs.sum(axis=0) % q
F = (confs[idx(1, 1)] == 0).astype(float)
sigma = [idx(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 1]
assert len(sigma) == 4 and idx(1, 1) not in sigma
for a in sigma:
    for b in sigma:
        assert (a, b) not in bonds

worst_lhs = 0.0
worst_cond = 0.0
count_cond = 0
trials = 300
for t in range(trials):
    Kmax = rng.uniform(0.0, 0.8)
    hmax = rng.uniform(0.0, 0.8)
    beta = rng.uniform(0.2, 2.0)
    f = {bd: rng.uniform(-Kmax, Kmax, size=(q, q)) for bd in bonds}
    h = rng.uniform(-hmax, hmax, size=(n, q))
    E = np.zeros(q ** n)
    for i in range(n):
        E += h[i][confs[i]]
    for (a, b) in bonds:
        E += f[(a, b)][confs[a], confs[b]]
    w = np.exp(-beta * (E - E.min()))
    w /= w.sum()
    kap = 0.0
    for i in range(n):
        osc_h = h[i].max() - h[i].min()
        s = osc_h
        for j in nb[i]:
            tab = f[(i, j)] if (i, j) in f else f[(j, i)].T
            s += (tab.max(axis=0) - tab.min(axis=0)).max()      # max over b of the oscillation in a
        kap = max(kap, s)
    eta = np.exp(-beta * kap)
    rho = (1 - eta) ** 4
    for k in (1, 2):
        psi = np.exp(2j * np.pi * k * T / q)
        lhs = abs((w * F * psi).sum())
        worst_lhs = max(worst_lhs, lhs / rho)
    if q * rho < 1:
        gF = (w * F).sum()
        for g in range(q):
            sel = T == g
            cond = (w * F * sel).sum() / (w * sel).sum()
            bound = 2 * q * rho / (1 - q * rho)
            worst_cond = max(worst_cond, abs(cond - gF) / bound)
        count_cond += 1

print("draws:", trials)
print("max of |E[F psi(T)]| / (1-eta)^4 over all draws and both characters:", round(worst_lhs, 6))
print("draws where the conditional bound is non-vacuous:", count_cond)
print("max of |P(F|T=g)-P(F)| / bound over those:", round(worst_cond, 6))
