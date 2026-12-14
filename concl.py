CONCL = [r"""
## What the notebook shows

1. The 13 measurements are correlated (14 of 78 pairs have |r| above 0.5; total phenols and flavanoids have r = 0.865), so they carry fewer than 13 independent directions.
2. The three rules disagree. Kaiser's rule keeps 3 components, the 80% variance rule needs 5, and parallel analysis keeps 3: the third eigenvalue (1.446) only just clears the shuffled-data 95th percentile (1.325), while the fourth (0.919) falls well below its threshold (1.240).
3. The first three components explain 66.5% of the variance (36.2%, 19.2% and 11.1%). In the bootstrap they are stable: the median |cos| with the full-data direction is 0.995, 0.986 and 0.966. PC4 and PC5 are not (median |cos| 0.809 and 0.712, above 0.9 in only 34% and 21% of resamples), so their directions should not be interpreted.
4. PC1 is mostly a phenol axis (flavanoids 0.92, total phenols 0.86, OD280/OD315 0.82, with non-flavanoid phenols at -0.65). PC2 is mostly colour intensity (0.84), alcohol (0.76) and proline (0.58).
5. For telling the cultivars apart, two components already give 96.1% cross-validated accuracy, against 84.4% with one and 98.2% with all 13. Without standardising, PCA puts 99.8% of the variance on proline alone and two components give only 68.7%.

## Caveats

There are 178 wines from three cultivars in one region of Italy, so none of this says anything about wine in general. The three rules answer slightly different questions, and parallel analysis with a 95th percentile threshold is itself a choice; with the mean threshold the answer is the same here (3). PCA is linear and unsupervised: the classifier result shows the cultivars are separable in the first two components, not that those components were built for that task. The accuracies come from 10 x 10-fold cross-validation on the same small data set, so differences of one or two points between values of k are within fold-to-fold noise (standard deviations of 3 to 5 points).
"""]
