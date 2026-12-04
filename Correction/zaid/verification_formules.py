"""
Vérification numérique des formules du rapport E1 et mesure des optimisations.
Prototype jetable : sert de base aux futurs tests unitaires (oracle = scipy / scikit-learn / numpy).
Graine fixe : SEED = 20261108.
"""
import json, time
import numpy as np
from scipy import stats, special
from scipy.optimize import minimize_scalar
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.base import BaseEstimator, ClassifierMixin

SEED = 20261108
rng = np.random.default_rng(SEED)
R = {}          # résultats d'exactitude : écart maximal
B = {}          # benchmarks : secondes


def timeit(f, repeat=3):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best


# ---------------------------------------------------------------- 1. G1, G2
x = rng.lognormal(0, 0.8, 5000)
n = len(x); xb = x.mean()
m2, m3, m4 = [np.mean((x - xb) ** k) for k in (2, 3, 4)]
G1 = np.sqrt(n * (n - 1)) / (n - 2) * m3 / m2 ** 1.5
G2 = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * m4 / m2 ** 2 - 3 * (n - 1))
R["G1 vs scipy.skew(bias=False)"] = abs(G1 - stats.skew(x, bias=False))
R["G2 vs scipy.kurtosis(bias=False)"] = abs(G2 - stats.kurtosis(x, bias=False))

# ---------------------------------------------------------------- 2. quantiles 7 et 8
def quantile_type(x, p, a, b):
    xs = np.sort(x); n = len(xs)
    h = (n + a) * p + b          # type 7 : a=-1 , b=1 ; type 8 : a=1/3 , b=1/3
    j = int(np.floor(h)); g = h - j
    lo = xs[min(max(j, 1), n) - 1]; hi = xs[min(max(j + 1, 1), n) - 1]
    return (1 - g) * lo + g * hi

ps = [0.05, 0.25, 0.5, 0.75, 0.95]
xs_small = rng.normal(size=37)
R["quantile type 7 vs numpy linear"] = max(abs(quantile_type(xs_small, p, -1, 1) - np.quantile(xs_small, p, method="linear")) for p in ps)
R["quantile type 8 vs numpy median_unbiased"] = max(abs(quantile_type(xs_small, p, 1/3, 1/3) - np.quantile(xs_small, p, method="median_unbiased")) for p in ps)

# ---------------------------------------------------------------- 3. Z modifié
med = np.median(x); mad = np.median(np.abs(x - med))
M = 0.6745 * (x - med) / mad
M_scipy = (x - med) / stats.median_abs_deviation(x, scale="normal")
R["Z modifié vs scipy (scale=normal), écart relatif"] = float(np.max(np.abs(M - M_scipy)) / np.max(np.abs(M_scipy)))
R["0,6745 vs Phi^-1(0,75)"] = abs(0.6745 - stats.norm.ppf(0.75))
big = rng.normal(size=2_000_000)
R["MAD/0,6745 vs sigma (n=2e6, N(0,1))"] = abs(stats.median_abs_deviation(big) / 0.6745 - 1.0)

# ---------------------------------------------------------------- 4. poids de classes
y = rng.choice([0, 1, 2], size=1000, p=[0.7, 0.25, 0.05])
cnt = np.bincount(y); K = len(cnt)
w = len(y) / (K * cnt)
R["w_k vs compute_class_weight"] = float(np.max(np.abs(w - compute_class_weight("balanced", classes=np.arange(K), y=y))))
R["somme n_k*w_k = n"] = abs(float(np.sum(cnt * w)) - len(y))

# ---------------------------------------------------------------- 5. V de Cramér corrigé (Bergsma)
def cramer(table, corrected):
    t = np.asarray(table, float); n = t.sum(); r, c = t.shape
    e = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n
    phi2 = ((t - e) ** 2 / e).sum() / n
    if not corrected:
        return np.sqrt(phi2 / min(r - 1, c - 1))
    phi2c = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1); cc = c - (c - 1) ** 2 / (n - 1)
    return np.sqrt(phi2c / min(rc - 1, cc - 1))

r_, c_, n_ = 10, 10, 200
plain, corr, phi2s = [], [], []
for _ in range(2000):
    a = rng.integers(0, r_, n_); b = rng.integers(0, c_, n_)       # indépendance exacte
    t = np.zeros((r_, c_)); np.add.at(t, (a, b), 1)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]
    plain.append(cramer(t, False)); corr.append(cramer(t, True))
    e = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n_
    phi2s.append(((t - e) ** 2 / e).sum() / n_)
R["V de Cramér non corrigé, moyenne sous indépendance (10x10, n=200)"] = float(np.mean(plain))
R["V de Cramér corrigé, moyenne sous indépendance (10x10, n=200)"] = float(np.mean(corr))
R["E[phi^2] simulé (indépendance)"] = float(np.mean(phi2s))
R["(r-1)(c-1)/(n-1) théorique"] = (r_ - 1) * (c_ - 1) / (n_ - 1)

# ---------------------------------------------------------------- 6. VIF = diag(inv(corr))
Xv = rng.normal(size=(5000, 8)); Xv[:, 1] = Xv[:, 0] * 0.9 + 0.3 * Xv[:, 1]; Xv[:, 5] = Xv[:, 2] + Xv[:, 3] + 0.5 * Xv[:, 5]
def vif_regression(X):
    out = []
    for j in range(X.shape[1]):
        A = np.column_stack([np.ones(len(X)), np.delete(X, j, 1)])
        beta, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        res = X[:, j] - A @ beta
        r2 = 1 - res.var() / X[:, j].var()
        out.append(1 / (1 - r2))
    return np.array(out)
vif_inv = np.diag(np.linalg.inv(np.corrcoef(Xv, rowvar=False)))
R["VIF diag(inv(corr)) vs régressions"] = float(np.max(np.abs(vif_inv - vif_regression(Xv))))

Xb = rng.normal(size=(20000, 150))
B["VIF 150 variables : p régressions (s)"] = timeit(lambda: vif_regression(Xb), 1)
B["VIF 150 variables : inverse de la matrice de corrélation (s)"] = timeit(lambda: np.diag(np.linalg.inv(np.corrcoef(Xb, rowvar=False))))

# ---------------------------------------------------------------- 7. fusion de moments (Chan / Pébay)
def moments(a):
    n = len(a); mu = a.mean(); d = a - mu
    return n, mu, (d ** 2).sum(), (d ** 3).sum(), (d ** 4).sum()

def merge(A, Bm):
    nA, muA, M2A, M3A, M4A = A; nB, muB, M2B, M3B, M4B = Bm
    n = nA + nB; d = muB - muA
    mu = muA + d * nB / n
    M2 = M2A + M2B + d ** 2 * nA * nB / n
    M3 = (M3A + M3B + d ** 3 * nA * nB * (nA - nB) / n ** 2 + 3 * d * (nA * M2B - nB * M2A) / n)
    M4 = (M4A + M4B + d ** 4 * nA * nB * (nA ** 2 - nA * nB + nB ** 2) / n ** 3
          + 6 * d ** 2 * (nA ** 2 * M2B + nB ** 2 * M2A) / n ** 2 + 4 * d * (nA * M3B - nB * M3A) / n)
    return n, mu, M2, M3, M4

z = rng.lognormal(0, 1, 1_000_001) + 1e6                      # moyenne grande : test de stabilité
chunks = np.array_split(z, 37)
acc = moments(chunks[0])
for ch in chunks[1:]:
    acc = merge(acc, moments(ch))
full = moments(z)
R["fusion par blocs : moyenne"] = abs(acc[1] - full[1]) / abs(full[1])
for i, nm in zip((2, 3, 4), ("M2", "M3", "M4")):
    R[f"fusion par blocs : {nm} (écart relatif)"] = abs(acc[i] - full[i]) / abs(full[i])

# Welford
def welford(a):
    n = 0; mu = 0.0; M2 = 0.0
    for v in a:
        n += 1; d = v - mu; mu += d / n; M2 += d * (v - mu)
    return M2 / (n - 1)
zz = z[:200_000]
naive = (np.mean(zz ** 2) - np.mean(zz) ** 2) * len(zz) / (len(zz) - 1)   # formule instable E[x²]-E[x]²
R["variance instable E[x^2]-E[x]^2 (écart relatif, moyenne 1e6)"] = abs(naive - zz.var(ddof=1)) / zz.var(ddof=1)
R["variance Welford (écart relatif, moyenne 1e6)"] = abs(welford(zz) - zz.var(ddof=1)) / zz.var(ddof=1)

# ---------------------------------------------------------------- 8. Box-Cox : maximum de vraisemblance profilée
yb = rng.lognormal(0.3, 0.7, 3000)
def negL(lmb):
    yl = np.log(yb) if abs(lmb) < 1e-12 else (yb ** lmb - 1) / lmb
    return (len(yb) / 2) * np.log(yl.var()) - (lmb - 1) * np.log(yb).sum()
lam_mine = minimize_scalar(negL, bracket=(-1, 1), method="brent").x
_, lam_scipy = stats.boxcox(yb)
R["Box-Cox lambda : recherche de Brent vs scipy.boxcox"] = abs(lam_mine - lam_scipy)
R["Box-Cox lambda (log-normale, attendu ~ 0)"] = float(lam_mine)

# ---------------------------------------------------------------- 9. lissage additif = moyenne a posteriori Beta-Binomiale
cat = rng.integers(0, 6, 2000); yt = (rng.random(2000) < (0.1 + 0.1 * cat)).astype(float)
m_s = 12.0
te = TargetEncoder(smooth=m_s, target_type="binary", cv=2, random_state=SEED).fit(cat.reshape(-1, 1), yt)
P = yt.mean()
mine = np.array([(yt[cat == c].sum() + m_s * P) / ((cat == c).sum() + m_s) for c in range(6)])
R["lissage additif vs TargetEncoder(smooth=12).encodings_"] = float(np.max(np.abs(mine - np.array(te.encodings_[0]))))
alpha_, beta_ = m_s * P, m_s * (1 - P)
post = np.array([(yt[cat == c].sum() + alpha_) / ((cat == c).sum() + alpha_ + beta_) for c in range(6)])
R["lissage additif = moyenne a posteriori Beta(mP, m(1-P))"] = float(np.max(np.abs(mine - post)))

# ---------------------------------------------------------------- 10. fuite par doublons : P = 2 r_train r_test
ntr, nva, nte = 0.70, 0.15, 0.15
N = 400_000
a = rng.choice(3, size=N, p=[ntr, nva, nte]); b = rng.choice(3, size=N, p=[ntr, nva, nte])
R["P(paire de doublons à cheval train/test) simulée"] = float(np.mean(((a == 0) & (b == 2)) | ((a == 2) & (b == 0))))
R["P théorique 2*r_train*r_test"] = 2 * ntr * nte
R["P(paire dans deux ensembles différents) simulée"] = float(np.mean(a != b))
R["P théorique 1-somme r_s^2"] = 1 - (ntr ** 2 + nva ** 2 + nte ** 2)

# ---------------------------------------------------------------- 11. allocation par plus grands restes (Hamilton)
def hamilton(counts_k, r_s):
    counts_k = np.asarray(counts_k)
    target = counts_k * r_s
    base = np.floor(target).astype(int)
    rest = int(round(target.sum())) - base.sum()
    order = np.argsort(-(target - base))
    base[order[:rest]] += 1
    return base
ck = np.array([713, 241, 46])
parts = {"train": 0.70, "val": 0.15, "test": 0.15}
alloc = {s: hamilton(ck, r) for s, r in parts.items()}
tot = sum(alloc.values())
R["allocation Hamilton : somme par classe = n_k (écart max)"] = int(np.max(np.abs(tot - ck)))
R["allocation Hamilton : taille du train vs round(0,70 n)"] = int(abs(alloc["train"].sum() - round(0.70 * ck.sum())))

# ---------------------------------------------------------------- 12. Kendall tau-b et coût
xk = rng.integers(0, 20, 600).astype(float); yk = xk + rng.integers(0, 20, 600)
def tau_b_naive(x, y):
    n = len(x); nc = nd = t1 = t2 = 0
    for i in range(n):
        dx = x[i + 1:] - x[i]; dy = y[i + 1:] - y[i]
        s = np.sign(dx) * np.sign(dy)
        nc += (s > 0).sum(); nd += (s < 0).sum()
        t1 += ((dx == 0) & (dy != 0)).sum(); t2 += ((dy == 0) & (dx != 0)).sum()
    n0 = n * (n - 1) / 2
    # n1, n2 = paires ex-aequo sur x (resp. y), y compris doubles
    n1 = sum(c * (c - 1) / 2 for c in np.unique(x, return_counts=True)[1])
    n2 = sum(c * (c - 1) / 2 for c in np.unique(y, return_counts=True)[1])
    return (nc - nd) / np.sqrt((n0 - n1) * (n0 - n2))
R["Kendall tau-b formule vs scipy"] = abs(tau_b_naive(xk, yk) - stats.kendalltau(xk, yk, variant="b").statistic)
for nn in (2000, 8000):
    xa = rng.normal(size=nn); ya = xa + rng.normal(size=nn)
    B[f"Kendall n={nn} : naïf O(n^2) vectorisé par ligne (s)"] = timeit(lambda: tau_b_naive(xa, ya), 1)
    B[f"Kendall n={nn} : scipy (arbre de Fenwick) (s)"] = timeit(lambda: stats.kendalltau(xa, ya, variant="b"))

# ---------------------------------------------------------------- 13. coût de la validation imbriquée
class Counter(BaseEstimator, ClassifierMixin):
    calls = 0
    def __init__(self, a=1): self.a = a
    def fit(self, X, y): Counter.calls += 1; self.classes_ = np.unique(y); return self
    def predict(self, X): return np.zeros(len(X), dtype=int)
Xc = rng.normal(size=(300, 3)); yc = rng.integers(0, 2, 300)
Kext, Kint, G = 5, 4, 6
Counter.calls = 0
for tr, te_ in KFold(Kext).split(Xc):
    GridSearchCV(Counter(), {"a": list(range(G))}, cv=Kint).fit(Xc[tr], yc[tr])
R["entraînements observés (nested CV)"] = Counter.calls
R["entraînements prévus K_ext(K_int*|G|+1)"] = Kext * (Kint * G + 1)

# ---------------------------------------------------------------- 14. quantiles : tri complet vs sélection
v = rng.normal(size=5_000_000)
qs = [0.25, 0.5, 0.75]
def q_sort(v):
    s = np.sort(v); n = len(s)
    return [s[int(np.floor((n - 1) * p))] for p in qs]
def q_part(v):
    n = len(v); idx = sorted({int(np.floor((n - 1) * p)) for p in qs} | {int(np.floor((n - 1) * p)) + 1 for p in qs})
    s = np.partition(v, idx)
    return [s[int(np.floor((n - 1) * p))] for p in qs]
assert q_sort(v) == q_part(v)
B["3 quantiles, n=5e6 : tri complet (s)"] = timeit(lambda: q_sort(v), 2)
B["3 quantiles, n=5e6 : sélection np.partition (s)"] = timeit(lambda: q_part(v), 2)

# un seul quantile (médiane) : tri complet vs sélection
kth = len(v) // 2
B["1 quantile (médiane), n=5e6 : tri complet (s)"] = timeit(lambda: np.sort(v)[kth], 2)
B["1 quantile (médiane), n=5e6 : sélection np.partition (s)"] = timeit(lambda: np.partition(v, kth)[kth], 2)

# ---------------------------------------------------------------- 15. corrélations par produit matriciel
Xm = rng.normal(size=(30000, 120))
def corr_loop(X):
    p = X.shape[1]; C = np.empty((p, p))
    for i in range(p):
        for j in range(p):
            C[i, j] = np.corrcoef(X[:, i], X[:, j])[0, 1]
    return C
def corr_matmul(X):
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    return Z.T @ Z / (len(X) - 1)
sub = Xm[:, :40]
R["corrélations produit matriciel vs boucle (écart max)"] = float(np.max(np.abs(corr_loop(sub) - corr_matmul(sub))))
B["Corrélation 40 variables : double boucle (s)"] = timeit(lambda: corr_loop(sub), 1)
B["Corrélation 40 variables : produit matriciel Z'Z (s)"] = timeit(lambda: corr_matmul(sub))
B["Corrélation 120 variables : produit matriciel Z'Z (s)"] = timeit(lambda: corr_matmul(Xm))

json.dump({"exactitude": R, "benchmarks": B}, open("verif_resultats.json", "w"), indent=1, ensure_ascii=False)
for k, vv in R.items(): print(f"{k:75s} {vv:.3e}" if isinstance(vv, float) else f"{k:75s} {vv}")
print()
for k, vv in B.items(): print(f"{k:75s} {vv:.4f}")
