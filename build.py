import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# How many dimensions does wine chemistry need? PCA with parallel analysis and a bootstrap

Data: the UCI Wine data set (Aeberhard and Forina, 1991), 178 wines from three cultivars grown in the same region of Italy, each with 13 chemical measurements. Source: `archive.ics.uci.edu/dataset/109/wine`, file `wine.data`.

The question: the 13 measurements are strongly correlated, so how many independent directions do they really carry? Principal component analysis (PCA) gives one answer for every cut-off rule, so I compare three rules (Kaiser's eigenvalue-above-one, 80% of variance, and Horn's parallel analysis), check how stable each component is with a bootstrap, and then ask a separate supervised question: how many components does a classifier need to tell the three cultivars apart?
""")
code(r"""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/wine.data"):
    import urllib.request
    urllib.request.urlretrieve("https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data", "data/wine.data")
cols = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols", "flavanoids",
        "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue", "od280_od315", "proline"]
df = pd.read_csv("data/wine.data", header=None, names=["cultivar"] + cols)
X = df[cols].to_numpy(float); g = df.cultivar.to_numpy(); n, p = X.shape
print("wines:", n, "| measurements:", p, "| missing values:", int(df.isna().sum().sum()))
print("wines per cultivar:", df.cultivar.value_counts().sort_index().to_dict())
print(df[cols].describe().T[["mean", "std", "min", "max"]].round(2))
print("\nlargest / smallest standard deviation: %.0f" % (X.std(0, ddof=1).max() / X.std(0, ddof=1).min()))
""")
code(r"""
Rm = np.corrcoef(X, rowvar=False); iu = np.triu_indices(p, 1); r = Rm[iu]
print("pairs of measurements:", len(r), "| |r| > 0.5:", int((np.abs(r) > 0.5).sum()), "| |r| > 0.7:", int((np.abs(r) > 0.7).sum()))
k = np.argmax(np.abs(r)); print("strongest pair: %s and %s, r = %.3f" % (cols[iu[0][k]], cols[iu[1][k]], r[k]))
NAVY, OR_, BL, GR = "#111b2e", "#e2552f", "#2c6fbb", "#5b6b87"
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(Rm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(p)); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(p)); ax.set_yticklabels(cols, fontsize=8)
plt.colorbar(im, fraction=0.046); ax.set_title("Correlation between the 13 measurements")
plt.tight_layout(); plt.savefig("figures/correlation.png", dpi=140); plt.show()
""")
md(r"""
## Method and equations

The measurements sit on very different scales (proline is in the hundreds, hue near one), so each column is standardised first, $z_{ij} = (x_{ij}-\bar x_j)/s_j$. PCA is then the eigendecomposition of the sample correlation matrix

$$R = \frac{1}{n-1} Z^\top Z = V \Lambda V^\top, \qquad \Lambda = \mathrm{diag}(\lambda_1 \ge \dots \ge \lambda_p), \qquad \sum_j \lambda_j = p = 13.$$

The $j$-th component scores are $t_j = Z v_j$, and component $j$ explains a share $\lambda_j / p$ of the total variance. Keeping the first $k$ components gives the best rank-$k$ approximation of $Z$ in squared error (Eckart and Young).

Three rules for choosing $k$:

1. Kaiser: keep components with $\lambda_j > 1$, that is, components carrying more variance than one standardised variable.
2. Cumulative variance: the smallest $k$ with $\sum_{j\le k}\lambda_j / p \ge 0.80$.
3. Horn's parallel analysis: shuffle each column independently, which keeps every marginal distribution but destroys the correlations, and recompute the eigenvalues. Repeat $B = 1000$ times and keep component $j$ only if $\lambda_j$ beats the 95th percentile of the shuffled $\lambda_j^{(b)}$.

Stability: in $B = 1000$ bootstrap resamples of the wines I recompute $\lambda_j$ and the eigenvector $v_j^{(b)}$, and measure agreement with the full-data eigenvector by $|\cos\theta_j| = |v_j^\top v_j^{(b)}|$ (sign is arbitrary in PCA, hence the absolute value).

The supervised check fits a multinomial logistic regression, $P(y=c\mid t) = \exp(\beta_c^\top t)/\sum_{c'}\exp(\beta_{c'}^\top t)$, on the first $k$ component scores, with scaling and PCA refitted inside each training fold, under 10-fold cross-validation repeated 10 times.
""")
code(r"""
Z = StandardScaler().fit_transform(X)
lam, V = np.linalg.eigh(np.corrcoef(Z, rowvar=False)); o = lam.argsort()[::-1]; lam, V = lam[o], V[:, o]
sk = PCA().fit(Z)
print("sum of eigenvalues: %.4f | max gap to sklearn eigenvalues: %.2e" % (lam.sum(), np.abs(lam - sk.explained_variance_ * (n - 1) / n).max()))
E = pd.DataFrame({"eigenvalue": lam, "share": lam / p, "cumulative": np.cumsum(lam) / p}, index=["PC%d" % (j + 1) for j in range(p)])
print(E.round(3).to_string())
k_kaiser = int((lam > 1).sum()); k_80 = int(np.argmax(np.cumsum(lam) / p >= 0.80) + 1)
print("\nKaiser rule keeps", k_kaiser, "| 80% variance needs", k_80)
""")
code(r"""
rng = np.random.default_rng(2026); B = 1000
perm = np.empty((B, p))
for b in range(B):
    Zs = np.column_stack([rng.permutation(Z[:, j]) for j in range(p)])
    perm[b] = np.sort(np.linalg.eigvalsh(np.corrcoef(Zs, rowvar=False)))[::-1]
q95 = np.percentile(perm, 95, axis=0); pm = perm.mean(0)
PA = pd.DataFrame({"observed": lam, "shuffled mean": pm, "shuffled 95th pct": q95}, index=E.index)
PA["keep"] = PA.observed > PA["shuffled 95th pct"]
print(PA.head(6).round(3).to_string())
k_pa = int(np.argmin(PA.keep.to_numpy())) if not PA.keep.all() else p
print("\nparallel analysis keeps", k_pa, "components")
E.join(PA[["shuffled mean", "shuffled 95th pct"]]).to_csv("results_eigenvalues.csv")
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 5))
j = np.arange(1, p + 1)
ax.plot(j, lam, "o-", color=NAVY, lw=2.5, label="observed eigenvalue")
ax.plot(j, q95, "s--", color=OR_, lw=2, label="95th percentile, shuffled data (1,000 runs)")
ax.axhline(1, color=GR, lw=1, ls=":", label="Kaiser line (eigenvalue 1)")
ax.set_xticks(j); ax.set_xlabel("component"); ax.set_ylabel("eigenvalue"); ax.legend(frameon=False)
ax.set_title("Scree plot with parallel analysis"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/scree_parallel.png", dpi=140); plt.show()
""")
md(r"""
## Bootstrap stability of eigenvalues and components
""")
code(r"""
rng2 = np.random.default_rng(7); bl = np.empty((B, p)); cosv = np.empty((B, 5))
for b in range(B):
    idx = rng2.integers(0, n, n); Zb = StandardScaler().fit_transform(X[idx])
    lb, Vb = np.linalg.eigh(np.corrcoef(Zb, rowvar=False)); ob = lb.argsort()[::-1]
    bl[b] = lb[ob]; cosv[b] = np.abs((V[:, :5] * Vb[:, ob][:, :5]).sum(0))
S = pd.DataFrame({"eigenvalue": lam[:5], "boot 2.5%": np.percentile(bl, 2.5, 0)[:5], "boot 97.5%": np.percentile(bl, 97.5, 0)[:5],
                  "median |cos|": np.median(cosv, 0), "share |cos| > 0.9": (cosv > 0.9).mean(0)}, index=E.index[:5])
print(S.round(3).to_string()); S.to_csv("results_bootstrap.csv")
""")
md(r"""
## What the first two components measure
""")
code(r"""
L = pd.DataFrame(V[:, :3] * np.sqrt(lam[:3]), index=cols, columns=["PC1", "PC2", "PC3"])   # loadings = correlation of variable with component
sg = np.array([np.sign(L.loc["flavanoids", "PC1"]), np.sign(L.loc["color_intensity", "PC2"])])
L["PC1"] *= sg[0]; L["PC2"] *= sg[1]
print(L.round(2).sort_values("PC1").to_string())
T = Z @ V[:, :2] * sg
fig, ax = plt.subplots(figsize=(7.5, 6))
for c, col in zip([1, 2, 3], [NAVY, OR_, BL]):
    ax.scatter(T[g == c, 0], T[g == c, 1], s=22, color=col, alpha=.8, label="cultivar %d" % c)
ax.set_xlabel("PC1 (%.1f%% of variance)" % (100 * lam[0] / p)); ax.set_ylabel("PC2 (%.1f%% of variance)" % (100 * lam[1] / p))
ax.legend(frameon=False); ax.set_title("Wines on the first two components (labels not used by PCA)"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/pc_scores.png", dpi=140); plt.show()
np.save("data/scores_pc12.npy", T)
""")
md(r"""
## Supervised check: how many components does a classifier need?

PCA never sees the cultivar labels. Here the labels are used only to score a classifier built on the first $k$ components, which is a different question from how many components describe the data.
""")
code(r"""
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=1)
rows = []
for k in range(1, p + 1):
    m = make_pipeline(StandardScaler(), PCA(n_components=k), LogisticRegression(max_iter=5000))
    s = cross_val_score(m, X, g, cv=cv, scoring="accuracy"); rows.append((k, s.mean(), s.std()))
A = pd.DataFrame(rows, columns=["k", "cv accuracy", "sd over folds"]); print(A.round(3).to_string(index=False))
A.to_csv("results_cv_accuracy.csv", index=False)
raw = make_pipeline(PCA(n_components=2), LogisticRegression(max_iter=5000))
s_raw = cross_val_score(raw, X, g, cv=cv, scoring="accuracy")
print("\nwithout standardising, 2 components: accuracy %.3f (sd %.3f)" % (s_raw.mean(), s_raw.std()))
p_raw = PCA().fit(X); print("unscaled PCA: PC1 explains %.3f of variance and its largest weight is on %s (%.3f)" % (p_raw.explained_variance_ratio_[0], cols[np.abs(p_raw.components_[0]).argmax()], np.abs(p_raw.components_[0]).max()))
""")
if os.path.exists("concl.py"):
    exec(open("concl.py", encoding="utf-8").read())
    for s in CONCL: md(s)
nb.cells = C
nbf.write(nb, "wine_pca.ipynb")
