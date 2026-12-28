## Dropout-Consistency Training

This experiment compares consistency across dropout masks with ordinary regularization. It differs from [ACT](../../README.md) in the dataset, architecture and loss. DCT uses squared differences in probabilities on tabular data. ACT uses symmetric KL on images, varying both the augmentation and dropout masks.

Turney (1995) argued that a good learner should produce essentially the same concept when trained on two independent samples from the same distribution. He measured this *stability* as **agreement**: train two models on separate samples and count how often they give the same label on new data. The machine-learning literature now calls the opposite quantity **prediction churn**.

**Dropout-Consistency Training (DCT)** tries to build stability into a single model. Each minibatch is run through the network n times, each time with a different random dropout mask. The loss is the cross-entropy plus a penalty on how much those n predictions disagree:

```python
def dct_loss(model, x, y, n_passes=5, lam=1.5):
    logits = [model(x) for _ in range(n_passes)]                  # dropout on
    ce = mean(cross_entropy(z, y) for z in logits)
    penalty = mean(mse(softmax(z_i), softmax(z_j)) for i < j)
    return ce + lam * penalty
```

**Bottom line.** At λ=5, DCT raised mean agreement by 0.4 to 2.2 percentage points across five samples. Simply raising the dropout rate from 0.3 to 0.5 gave similar average agreement with one forward pass instead of five. On High Noise, DCT was 1.79 points more accurate than higher dropout. That accuracy advantage did not clearly extend to the other four samples.

### Why you'd expect this (the mechanism)

- **The penalty is the variance of the predictions across dropout masks.** The average squared difference between two independent draws of anything is twice its variance. So the pairwise penalty is 2·Var_mask(p(x)). Fraternal dropout (Zolna et al. 2018) proves the same identity, and `test_pairwise_mse_is_twice_variance_across_masks` checks it numerically.
- **For a linear layer, that variance is a weighted ridge penalty.** With dropout rate q, the logit's variance across masks is q/(1−q)·Σⱼ wⱼ²xⱼ². That's an L2 penalty on the weights, weighted by the data (Wager, Wang & Liang 2013); `test_linear_dropout_variance_is_weighted_ridge` checks it.
- **The variance within a model is different from disagreement between models.** Models trained on separate samples can give different hard labels even if each is insensitive to dropout. We compare both accuracy and agreement to see what the penalty buys.

### Design

- **Data:** the notebook's three synthetic datasets (High Noise, Small Sample, High Dim), plus Breast Cancer and a 3,000-row sample of UCI Adult. The old README claimed Adult results; the notebook never ran Adult.
- **Splits:** 20 trials. Each holds out 30% as a test set and splits the rest into two disjoint halves. Each half trains one model, with its own standardization, and the pair is scored on the test set. On Adult each half also learns its own one-hot encoding, grouping categories observed fewer than 50 times in that half. Every arm sees the same splits, so differences are paired by trial.
- **Arms:**

| Arm | What it is |
|---|---|
| `standard` | the notebook's MLP: dropout 0.3, one pass |
| `5 passes` | five dropout passes with cross-entropy averaged and no penalty: DCT's compute, without the penalty |
| `DCT lam=0.5/1.5/5` | the README's loss, cross-entropy averaged over passes |
| `DCT lam=1.5, CE on pass 1` | the notebook's variant: cross-entropy on the first pass only |
| `wd=0.1`, `wd=1`, `dropout=0.5` | ordinary regularizers, which trace out the comparison frontier |

- **Metrics:**
  - `agree`: the share of test points where the two models give the same label.
  - `excess_agree`: agreement above what the two accuracies would produce if their errors were independent.
  - `soft_agree`: the old metric, exp(−symmetric KL).
  - `confidence`: the mean top predicted probability.

### Results

Paired change against `standard`, as mean ± SE over 20 trials, in fractions. Each dataset is drawn once, then split repeatedly. Uncertainty here concerns splits and training seeds conditional on those observations.

| Dataset | | Δ accuracy | Δ agreement | Δ soft agreement (old metric) | Δ confidence |
|---|---|---|---|---|---|
| Adult | DCT λ=5 | +0.008 ± .001 | +0.021 ± .003 | +0.005 | +0.000 |
| | **dropout 0.5** | +0.008 ± .001 | **+0.024 ± .002** | +0.097 | −0.020 |
| High Noise | DCT λ=5 | +0.007 ± .004 | +0.022 ± .006 | +0.038 | −0.021 |
| | dropout 0.5 | −0.011 ± .003 | +0.015 ± .005 | +0.090 | −0.052 |
| Small Sample | DCT λ=5 | +0.002 ± .003 | +0.011 ± .007 | +0.020 | −0.008 |
| | dropout 0.5 | −0.001 ± .004 | +0.013 ± .007 | +0.068 | −0.028 |
| High Dim | DCT λ=5 | +0.002 ± .004 | +0.011 ± .006 | −0.038 | +0.006 |
| | dropout 0.5 | +0.001 ± .004 | +0.012 ± .006 | +0.183 | −0.044 |
| Breast Cancer | DCT λ=5 | +0.001 ± .001 | +0.004 ± .002 | −0.014 | +0.002 |
| | dropout 0.5 | +0.001 ± .001 | +0.005 ± .002 | +0.024 | −0.001 |

The notebook's variant, `DCT lam=1.5, CE on pass 1`, lands in the same place: +0.005 to +0.020 agreement. The full table is in `results/paired_vs_standard.csv`.

![Paired change in accuracy and agreement](results/frontier.png)

What the table shows:

1. **High Noise stands out on accuracy.** Subtract dropout 0.5 from DCT λ=5 within each split. Accuracy rises by 1.79 percentage points on average (paired 95% t interval +1.16 to +2.42), with gains in 19 of 20 splits. Agreement rises by 0.67 points (−0.34 to +1.67). These are exploratory comparisons on one synthetic sample of 700 observations, with 210 held out per split. The other four accuracy intervals and all five agreement intervals include zero.
2. **Soft agreement is sensitive to confidence.** For example, on High Dim, raising dropout to 0.5 added 0.183 to soft agreement and 0.012 to hard agreement while lowering confidence by 0.044.
3. **Five passes without the penalty** changed mean agreement by −0.5 to +0.3 points across samples. The estimates leave room for effects in either direction.

### Novelty

- **The method is fraternal dropout (Zolna et al., ICLR 2018) with n > 2 passes.** Fraternal dropout uses an L2 penalty on pre-softmax outputs; R-Drop (Wang et al. 2021) uses KL. Multiple consistency passes and a choice of distance function are routine variations.
- **The evaluation target is not new either.** Measuring stability as agreement between independently trained models is the "prediction churn" problem: Milani Fard et al. (2016), Bhojanapalli et al. (2021), Bahri & Jiang (2021). That literature already reduces churn with entropy regularization, co-distillation and locally adaptive label smoothing, which are the right comparisons for any churn claim.
- **What would be a contribution:** showing that a churn-reduction method beats the regularization frontier on real benchmarks. DCT does not do that here.

### What was wrong before

- **The results table was a placeholder.** The README reported IMDB, CIFAR-10, Adult and MIMIC-II numbers, then said "*Numbers are illustrative; plug in the latest run when available.*" The notebook only ran four small tabular datasets.
- **The README described a different comparison from the one the code ran.** It said model A (standard) and model D (DCT) were trained on the two halves and compared with each other. The code compared two models trained with the same method, which is the correct design.
- **The metric, exp(−symmetric KL), rewards low confidence.** There was no hard-label agreement, no accuracy-adjusted agreement, and no matched-compute or regularization baseline.
- **The README's loss and the notebook's loss differ.** The README averages cross-entropy over passes; the notebook uses the first pass only. Both are now tested.
- **Uncertainty was reported as a ± SD over 6 trials, not paired.**

### Reproduce

From the repository root:

```
uv sync
uv run python contrasts.py  # paired intervals from saved trial rows
make dct    # reuses completed datasets and rebuilds the figure and table
make ci     # black, isort, flake8, pytest (includes this experiment's tests)
```

To fit again without reusing the checked-in CSVs, run `uv run python experiments/dct/experiment.py --out fresh-results` from the repository root with an empty output directory.

### References

- Turney, P. (1995). Bias and the quantification of stability. *Machine Learning* 20: 23–33.
- Zolna, K., Arpit, D., Suhubdy, D. & Bengio, Y. (2018). [Fraternal dropout](https://arxiv.org/abs/1711.00066). *ICLR*.
- Wang et al. (2021). R-Drop: Regularized dropout for neural networks. *NeurIPS*.
- Wager, S., Wang, S. & Liang, P. (2013). Dropout training as adaptive regularization. *NeurIPS*.
- Milani Fard, M. et al. (2016). [Launch and iterate: reducing prediction churn](https://papers.nips.cc/paper/2016/file/dc5c768b5dc76a084531934b34601977-Reviews.html). *NeurIPS*.
- Bhojanapalli, S. et al. (2021). [On the reproducibility of neural network predictions](https://arxiv.org/abs/2102.03349).
- Bahri, D. & Jiang, H. (2021). [Locally adaptive label smoothing for predictive churn](https://arxiv.org/abs/2102.05140). *ICML*.
