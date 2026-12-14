import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "github.com/Dionlucil/wine-pca-dimensions"
P = {}
P[1] = dict(
li="""Part 1 of 4. How many dimensions does wine chemistry need?

The UCI Wine data set (Aeberhard and Forina, 1991) has 178 wines from three cultivars grown in one region of Italy, each with 13 chemical measurements: alcohol, phenols, colour intensity, proline and so on.

Many of these move together. 14 of the 78 pairs have a correlation above 0.5 in absolute value, and total phenols and flavanoids have r = 0.865. So 13 columns do not mean 13 independent pieces of information.

The question for this series: how many directions does the data really carry, how stable are they, and how many does it take to tell the three cultivars apart? Method and equations next.

#DataScience #MachineLearning #PCA #Python""",
x="Part 1 of 4. How many dimensions does wine chemistry need? UCI Wine data: 178 wines, 3 cultivars, 13 measurements. 14 of 78 pairs have |r| > 0.5 (phenols vs flavanoids r = 0.865). How many directions does it really carry? #DataScience #PCA",
th="Part 1 of 4. How many dimensions does wine chemistry need? The UCI Wine data has 178 wines from three cultivars in one region of Italy, each with 13 chemical measurements. 14 of the 78 pairs have a correlation above 0.5, and total phenols and flavanoids have r = 0.865. So how many independent directions does the data really carry, and how many does it take to tell the cultivars apart?")
P[2] = dict(
li="""Part 2 of 4. Method and equations.

The columns sit on very different scales (proline in the hundreds, hue near 1), so each one is standardised first. PCA is then the eigendecomposition of the correlation matrix, R = Z'Z/(n-1) = V Lambda V', and component j explains lambda_j / 13 of the variance.

Three rules for how many components to keep:
1. Kaiser: keep lambda_j > 1.
2. Keep enough to reach 80% of the variance.
3. Horn's parallel analysis: shuffle each column on its own 1,000 times, which keeps the distributions but breaks the correlations, and keep a component only if its eigenvalue beats the 95th percentile of the shuffled ones.

Stability comes from 1,000 bootstrap resamples, comparing each eigenvector with the full-data one by |cos theta|. Then a logistic regression on the first k components, scored by 10 x 10-fold cross-validation.

#Statistics #MachineLearning #DataScience""",
x="Part 2 of 4. Standardise, then eigendecompose R = VΛV'. Keep k by Kaiser (λ>1), 80% variance, or parallel analysis vs 1,000 column-shuffled copies. Bootstrap the eigenvectors, then 10x10-fold CV of a classifier on k PCs. #Statistics #MachineLearning",
th="Part 2 of 4. Each column is standardised, then PCA is the eigendecomposition of the correlation matrix, and component j explains lambda_j / 13 of the variance. Three rules pick how many to keep: eigenvalue above 1, 80% of the variance, and parallel analysis, which compares each eigenvalue with 1,000 copies of the data where every column is shuffled on its own. A bootstrap checks how stable each component is.")
P[3] = dict(
li="""Part 3 of 4. Three components are signal, the rest look like noise.

The chart puts the observed eigenvalues next to the 95th percentile from 1,000 column-shuffled copies of the data. The first three clear it: 4.71, 2.50 and 1.45. The third only just does (1.446 against 1.325). The fourth, 0.919, sits well below its threshold of 1.240.

The rules do not all agree. Kaiser and parallel analysis both say 3; the 80% variance rule asks for 5. The bootstrap backs the smaller number: the directions of PC1 to PC3 come back almost unchanged (median |cos| 0.995, 0.986, 0.966), while PC4 and PC5 wander (0.809 and 0.712).

#DataScience #DataVisualization #PCA""",
x="Part 3 of 4. Eigenvalues 4.71, 2.50, 1.45 beat the shuffled-data 95th percentile; PC4 (0.92 vs 1.24) does not. Kaiser and parallel analysis say 3, the 80% rule says 5. Bootstrap: PC1-3 stable, PC4-5 not. #DataScience #DataVisualization",
th="Part 3 of 4. Three components are signal, the rest look like noise. Against 1,000 column-shuffled copies of the data, the eigenvalues 4.71, 2.50 and 1.45 clear the 95th percentile, the third only just (1.446 vs 1.325). The fourth, 0.919, falls well short of 1.240. Kaiser and parallel analysis say 3, the 80% rule says 5, and the bootstrap shows PC4 and PC5 are unstable.")
P[4] = dict(
li=f"""Part 4 of 4. Results.

Three stable components explain 66.5% of the variance. PC1 is a phenol axis (flavanoids 0.92, total phenols 0.86), PC2 is mostly colour intensity and alcohol (0.84 and 0.76).

For telling the cultivars apart, two components already reach 96.1% cross-validated accuracy, against 84.4% with one and 98.2% with all 13. Skip the standardising and proline alone takes 99.8% of the variance; two components then give only 68.7%.

Caveats: 178 wines, three cultivars, one region, so nothing here generalises to wine as a whole. PCA never saw the labels, so the classifier result shows the cultivars happen to separate along these directions. Gaps of one or two points between values of k are within fold noise (sd 3 to 5 points).

Notebook, README and cards: {R}

#DataScience #MachineLearning #Python""",
x=f"Part 4 of 4. 3 stable PCs, 66.5% of variance. 2 PCs give 96.1% CV accuracy for the cultivars (13 give 98.2%). Unscaled, proline takes 99.8% of variance and 2 PCs give 68.7%. Small data, one region. {R} #DataScience #PCA",
th=f"Part 4 of 4. Three stable components explain 66.5% of the variance: a phenol axis, then colour and alcohol. Two components give 96.1% cross-validated accuracy for the cultivars, against 98.2% with all 13. Without standardising, proline takes 99.8% of the variance and two components give 68.7%. Caveat: 178 wines from one region only. Notebook: {R}")
for v in P.values(): v["ig"] = v["li"]
for k, v in P.items(): print(k, {a: len(b) for a, b in v.items()})
json.dump(P, open("posts.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
