"""Check of the forgetting estimate on a 4x4 box of Z/2 flux variables.

Random nearest-neighbour couplings K_b, random fields h_x and random boundary
spins, all bounded.  For each draw we compute exactly (2^16 configurations)

    L = | E[ F * prod_x sigma_x ] |,   F = 1[sigma_(1,1) = +1],

and the bound  R = (1 - exp(-beta*kappa))^8, where kappa is the largest
oscillation of a single-site energy given the rest, and 8 is the size of the
independent set Sigma of sites of the other colour than (1,1).  We also check
the conditional-class estimate |gamma(F | T=g) - gamma(F)| against its bound
2|G| rho / (1 - |G| rho) with rho = (1-eta)^8, whenever |G| rho < 1.
"""
import numpy as np

L = 4
n = L * L
rng = np.random.default_rng(20261224)

idx = lambda x, y: x * L + y
bonds = []
for x in range(L):
    for y in range(L):
        if x + 1 < L:
            bonds.append((idx(x, y), idx(x + 1, y)))
        if y + 1 < L:
            bonds.append((idx(x, y), idx(x, y + 1)))
bonds = np.array(bonds)
# configurations: bit i of the integer is the spin of site i (0 -> +1, 1 -> -1)
states = np.arange(2 ** n, dtype=np.uint32)
spins = np.empty((n, 2 ** n), dtype=np.int8)
for i in range(n):
    spins[i] = 1 - 2 * ((states >> i) & 1).astype(np.int8)
T = np.prod(spins, axis=0).astype(np.int8)          # class (product of all spins)
F = (spins[idx(1, 1)] == 1).astype(float)           # event on Lambda_0 = {(1,1)}
sigma_sites = [idx(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 1]  # opposite colour
assert idx(1, 1) not in sigma_sites and len(sigma_sites) == 8
# no two sites of Sigma are adjacent (checkerboard), so no bond couples two of them

worst_ratio = 0.0
worst_ratio_cond = 0.0
worst_ratio_ctrl = 0.0
count_cond = 0
for trial in range(400):
    Kmax = rng.uniform(0.0, 0.6)
    hmax = rng.uniform(0.0, 0.6)
    bmax = rng.uniform(0.0, 0.6)
    beta = rng.uniform(0.2, 2.0)
    K = rng.uniform(-Kmax, Kmax, size=len(bonds))
    h = rng.uniform(-hmax, hmax, size=n)
    # boundary field on the outer ring: each boundary site gets one coupling per exposed side
    bf = np.zeros(n)
    for x in range(L):
        for y in range(L):
            sides = (x == 0) + (x == L - 1) + (y == 0) + (y == L - 1)
            bf[idx(x, y)] = sum(rng.uniform(-bmax, bmax) * rng.choice([-1, 1]) for _ in range(sides))
    h_tot = h + bf
    E = -(K[:, None] * spins[bonds[:, 0]] * spins[bonds[:, 1]]).sum(axis=0) - (h_tot[:, None] * spins).sum(axis=0)
    w = np.exp(-beta * (E - E.min()))
    w /= w.sum()
    # kappa: largest oscillation of a single-site energy given the rest
    deg = np.zeros(n)
    for (a, b), k in zip(bonds, K):
        deg[a] += abs(k)
        deg[b] += abs(k)
    kappa = (2 * (np.abs(h_tot) + deg)).max()
    eta = np.exp(-beta * kappa)
    lhs = abs((w * F * T).sum())
    rhs = (1 - eta) ** 8
    worst_ratio = max(worst_ratio, lhs / rhs)
    worst_ratio_ctrl = max(worst_ratio_ctrl, lhs / (1 - eta) ** 15)
    # conditional-class estimate (class group Z/2, |G| = 2)
    rho = rhs
    if 2 * rho < 1:
        gF = (w * F).sum()
        for g in (1, -1):
            sel = (T == g)
            cond = (w * F * sel).sum() / (w * sel).sum()
            bound = 2 * 2 * rho / (1 - 2 * rho)
            worst_ratio_cond = max(worst_ratio_cond, abs(cond - gF) / bound)
        count_cond += 1

print("draws: 400")
print("max of |E[F psi(T)]| / (1-eta)^8 over all draws:", round(worst_ratio, 6))
print("draws where the conditional bound is non-vacuous:", count_cond)
print("max of |gamma(F|T=g)-gamma(F)| / bound over those:", round(worst_ratio_cond, 6))
print("control (all 15 other sites, NOT independent, bound (1-eta)^15): max ratio", round(worst_ratio_ctrl, 4), "(above 1 means the check can fail)")
