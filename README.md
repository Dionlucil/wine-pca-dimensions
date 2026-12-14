# How many dimensions does wine chemistry need?

The UCI Wine data set has 178 wines from three cultivars grown in one region of Italy, each with 13 chemical measurements. Many of those measurements move together, so this notebook asks how many independent directions they really carry. It runs principal component analysis on the standardised data, compares three rules for choosing the number of components, checks the stability of each component with a bootstrap, and then asks a separate supervised question: how many components a classifier needs to separate the three cultivars.

## Data

Aeberhard, S. and Forina, M. (1991). Wine [Dataset]. UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/109/wine (file `wine.data`, a copy is in `data/`). No missing values.

## Method

Each column is standardised, z = (x − mean) / sd, and PCA is the eigendecomposition of the correlation matrix

R = ZᵀZ / (n − 1) = V Λ Vᵀ, with the eigenvalues summing to 13.

Component j explains λⱼ / 13 of the variance. Three rules choose k: Kaiser (λⱼ > 1), the smallest k reaching 80% of the variance, and Horn's parallel analysis (keep λⱼ if it beats the 95th percentile of eigenvalues from 1,000 copies of the data with each column shuffled on its own). A bootstrap of 1,000 resamples measures how well each eigenvector is reproduced, by |cos θ| = |vⱼᵀ vⱼ⁽ᵇ⁾|. Finally a multinomial logistic regression on the first k component scores is scored by 10 x 10-fold cross-validation, with scaling and PCA refitted inside each fold.

## Results

| | value |
|---|---|
| Components kept: Kaiser / parallel analysis / 80% rule | 3 / 3 / 5 |
| Variance explained by PC1, PC2, PC3 | 36.2%, 19.2%, 11.1% (66.5% together) |
| PC3 eigenvalue vs shuffled 95th percentile | 1.446 vs 1.325 |
| PC4 eigenvalue vs shuffled 95th percentile | 0.919 vs 1.240 |
| Bootstrap median abs. cosine, PC1 to PC5 | 0.995, 0.986, 0.966, 0.809, 0.712 |
| CV accuracy with 1 / 2 / 13 components | 84.4% / 96.1% / 98.2% |
| 2 components without standardising | 68.7% |

PC1 is mostly a phenol axis (flavanoids 0.92, total phenols 0.86, OD280/OD315 0.82, non-flavanoid phenols −0.65). PC2 is mostly colour intensity (0.84), alcohol (0.76) and proline (0.58). Without standardising, proline alone takes 99.8% of the variance.

## Caveats

178 wines, three cultivars, one region: this says nothing about wine in general. The 95th percentile threshold in parallel analysis is a choice, although the mean threshold gives the same answer here. PCA is linear and never sees the labels, so the classifier result shows the cultivars happen to separate in the first two components. Accuracy differences of one or two points between values of k are within fold-to-fold noise (standard deviation 3 to 5 points).

## Files

- `wine_pca.ipynb` notebook with all outputs
- `build.py` builds the notebook, `cards.py` draws the four summary cards
- `figures/` correlation matrix, scree plot with parallel analysis, PC1 vs PC2 scores
- `results_*.csv` eigenvalues, bootstrap summary, cross-validated accuracy
- `cards/` 1080 x 1080 summary cards

Run with Python 3.10, numpy, pandas, scikit-learn and matplotlib: `python build.py`, then `jupyter nbconvert --to notebook --execute --inplace wine_pca.ipynb`.
