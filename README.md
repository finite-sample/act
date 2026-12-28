## Augmentation-Consistency Training

Turney (1995) argued that a good learner should produce essentially the same concept when trained on two independent samples from the same distribution. Stability here means **agreement**: train two models on disjoint samples and count how often they give the same label on new data. The machine-learning literature calls the opposite quantity **prediction churn**.

**Augmentation-Consistency Training (ACT)** runs each minibatch through the network as k randomly augmented views and adds a penalty for the views disagreeing:

```python
def act_loss(model, x, y, k=4, lam=0.5):
    logits = [model(augment(x)) for _ in range(k)]     # random crop + flip
    ce = mean(cross_entropy(z, y) for z in logits)
    penalty = mean(symmetric_kl(softmax(z_i), softmax(z_j)) for i < j)
    return ce + lam * penalty
```

**Bottom line.** On CIFAR-10 with 2,000 images per model, adding the ACT penalty (λ=0.5) to four-view augmentation raised agreement by **2.90 percentage points on clean labels and 3.28 points under label noise**. Accuracy fell 0.79 points on clean labels. Under noise the estimated change was −0.05 points, with a 95% interval from −1.12 to +1.02. This leaves room for an accuracy loss. ACT trains a single model in a single run, with no second network and no extra cost at prediction time. The test is narrow. It covers one small CNN, one dataset size and five trials. The loss itself is not new (see Novelty).

### Choosing a churn reducer

Paired change against `aug` (4 augmented views, cross-entropy only), mean over 5 trials, in percentage points. The ± values are paired SEs and are in the tables further down.

| Method | Prediction cost | Training | Clean Δacc / Δagree | Noisy Δacc / Δagree |
|---|---|---|---|---|
| label smoothing 0.2 | 1× | 1 model, 4 views | **+1.6** / +1.9 | +0.8 / +0.8 |
| ACT λ=0.5 | 1× | 1 model, 4 views | −0.8 / +2.9 | −0.05 / +3.3 |
| ACT λ=2 | 1× | 1 model, 4 views | −4.9 / +2.7 | −1.6 / +6.6 |
| ACT λ=0.5, k=2 | 1× | 1 model, 2 views (58% of the time) | −2.2 / +2.0 | −1.2 / +4.3 |
| co-distillation | 1× | 2 models trained jointly, 2 views each | −2.3 / +3.6 | −0.6 / +4.9 |
| ensemble of 4 | 4× | 4 models, 1 view each | −0.2 / **+9.6** | +0.1 / **+11.1** |

How to read it

- **If you can pay several forward passes per prediction, the ensemble gave the largest agreement gains.** They were roughly triple the gains for ACT λ=0.5 in both conditions. Under noise, the ensemble gained 11.1 points against 6.6 for ACT λ=2. Mean accuracy changed by less than a quarter point in either condition.
- **If you need one model and accuracy comes first, label smoothing had the highest average accuracy.** Its agreement gain on clean labels was close to the gain predicted by the independent, uniform-error benchmark below.
- **ACT λ=0.5 gave more agreement on average than label smoothing.** It adds one loss term, with no second network to train or hold in memory. The direct comparisons below show the accuracy cost and uncertainty about the extra agreement.
- **Co-distillation gave more agreement than ACT λ=0.5 on average**, by 0.7 points on clean labels and 1.6 under noise, at 0.6 to 1.6 points less accuracy. Increasing λ from 0.5 to 2 bought another 3.3 agreement points under noise. On clean labels it lost 4.1 accuracy points without increasing mean agreement.
- **ACT and the other single-model methods can be combined.** That was not tested here. Label smoothing + ACT and co-distillation + ACT are the obvious next arms.

Co-distillation trains two networks at once, so it holds two copies of the weights and optimizer state. Peak memory also depends on the activations retained across views. We did not measure peak memory.

### Why might this work?

- **Agreement measures variation in predicted labels.** The halves use different images and different training seeds, so either can change the predictions. Two models also agree when they make the same mistake. The useful comparison is how much agreement different methods achieve at comparable accuracy.
- **For small augmentations the penalty is approximately a gradient penalty.** Hold the dropout mask fixed and write a view as x + δ with small δ. Then KL(p(x+δ) ‖ p(x)) ≈ ½ δᵀ J(x)ᵀ F J(x) δ, where J is the Jacobian of the logits and F is the softmax Fisher matrix. This approximation need not describe a horizontal flip or a large crop.
- **The implemented penalty combines two changes.** Each forward pass samples both an augmentation and fresh dropout masks. Even identical inputs can earn a penalty in training mode. Comparing ACT with `aug` isolates the combined penalty. The [tabular experiment](experiments/dct) also changes the data, network and distance measure, so it cannot isolate the contribution of augmentation.
- **Label noise might matter** if consistency discourages fitting a flipped label. At λ=0.5, the estimated agreement gain was 0.38 points larger with noise than without (paired 95% interval −4.04 to +4.81). This comparison leaves both directions open.

### Design

- **Data:** CIFAR-10. In each of 5 trials, 4,000 training images are drawn and split into two disjoint halves of 2,000. In the *20% label noise* condition, each label has a 20% chance of being flipped to a uniformly chosen other class. Every arm sees the same pools, so differences are paired by trial. Both models of a pair are scored on the full **10,000-image test set with clean labels**.
- **Network:** the original notebook's small CNN (4 conv layers, dropout), AdamW, 30 epochs, batch 64.
- **Augmentation:** the standard CIFAR crop (reflect-pad 4, random 32×32 crop) and horizontal flip. A grid of real augmented views was inspected.
- **Arms.** All arms except `no-aug` use k = 4 views per batch, so they have the same forward-pass count and the same data in this comparison.

| Arm | What it is |
|---|---|
| `no-aug` | one view and no augmentation: the original notebook's baseline |
| `aug` | 4 augmented views, cross-entropy only. **This is the reference arm.** |
| `aug + wd=0.5`, `aug + wd=2` | plus AdamW weight decay (generic regularization) |
| `aug + label smooth 0.2` | plus label smoothing, the basis of Bahri & Jiang's (2021) churn method |
| `aug + min-entropy 0.5` | plus a penalty on prediction entropy, the churn regularizer of Bhojanapalli et al. (2021) |
| `ACT lam=0.5/2/8` | plus λ · symmetric KL between views |

- **Metrics:**
  - `agree`: the share of test images where the two models predict the same class.
  - `excess_agree`: agreement above a benchmark where the models err independently and choose uniformly among wrong classes.
  - `soft_agree`: the old metric, exp(−symmetric KL).
  - `confidence`: the mean top predicted probability.

  Hard agreement depends only on the argmax, so flattening the probabilities cannot change it. The soft metric can be moved that way.

### Results

The four-view `aug` baseline averaged 57.92% accuracy and 60.97% agreement on clean labels, and 51.99% accuracy and 53.19% agreement under noise. For ACT λ=0.5, paired 95% intervals in percentage points were +0.56 to +5.23 for clean agreement, +0.11 to +6.45 for noisy agreement and −1.245 to −0.331 for clean accuracy.

Intervals use the five paired trial differences and Student’s t with four degrees of freedom. They describe variation over training samples and seeds conditional on this dataset and test set. All settings were scored on the test set. There was no separate validation split, and the intervals do not adjust for choosing among settings.

Paired change against `aug`, as mean ± SE over 5 trials, in fractions:

| | Clean Δacc | Clean Δagree | Noisy Δacc | Noisy Δagree |
|---|---|---|---|---|
| `no-aug` (original baseline) | −0.108 ± .005 | −0.157 ± .005 | −0.126 ± .004 | −0.198 ± .004 |
| `aug + wd=0.5` | −0.009 ± .001 | +0.009 ± .006 | −0.010 ± .003 | +0.002 ± .005 |
| `aug + wd=2` | −0.061 ± .004 | −0.008 ± .007 | −0.049 ± .004 | +0.014 ± .021 |
| `aug + label smooth 0.2` | **+0.016 ± .004** | +0.019 ± .007 | +0.008 ± .002 | +0.008 ± .005 |
| `aug + min-entropy 0.5` | −0.000 ± .002 | +0.005 ± .008 | +0.001 ± .001 | +0.008 ± .005 |
| **`ACT lam=0.5`** | −0.008 ± .002 | **+0.029 ± .008** | −0.000 ± .004 | **+0.033 ± .011** |
| `ACT lam=2` | −0.049 ± .002 | +0.027 ± .016 | −0.016 ± .004 | **+0.066 ± .014** |
| `ACT lam=8` | −0.129 ± .006 | −0.021 ± .029 | −0.080 ± .004 | −0.000 ± .025 |

The full table, including excess agreement, soft agreement and confidence, is in `results/paired_vs_aug.csv`.

![Paired change in accuracy and agreement vs aug](results/frontier.png)

Head-to-head paired contrasts at the tested settings, in fractions:

| Contrast | Clean Δacc | Clean Δagree | Noisy Δacc | Noisy Δagree |
|---|---|---|---|---|
| ACT 0.5 − wd 0.5 | +0.001 ± .002 | +0.020 ± .008 | +0.009 ± .003 | +0.031 ± .010 |
| ACT 2 − wd 2 | +0.013 ± .006 | +0.036 ± .016 | +0.034 ± .003 | +0.051 ± .012 |
| ACT 0.5 − min-entropy | −0.007 ± .003 | +0.023 ± .004 | −0.001 ± .005 | +0.024 ± .007 |
| ACT 0.5 − label smooth | −0.024 ± .004 | +0.010 ± .005 | −0.009 ± .003 | +0.025 ± .011 |

What the tables show:

1. **ACT vs. weight decay.** In the comparisons above ACT averaged higher accuracy and 2 to 5 points more agreement. A λ of 0.5 and a weight decay of 0.5 have different meanings. These settings do not trace out a matched-accuracy frontier.
2. **Under label noise**, ACT λ=0.5 averaged 2.44 points more agreement than minimum entropy and 2.51 points more than fixed label smoothing. Against smoothing the agreement interval spans −0.50 to +5.52 points. ACT was less accurate in all five trials (mean −0.89 points). Locally adaptive smoothing was not tested.
3. **On clean labels**, ACT λ=0.5 averaged 0.96 points more agreement than label smoothing (−0.42 to +2.34) at 2.44 points less accuracy. Smoothing gained 0.002 ± 0.007 in excess agreement over `aug`. The two can also be combined, which was not tested.
4. **Minimum entropy** raised confidence. The mean changes in accuracy and agreement were each under one point.
5. **λ = 8** reduced mean accuracy in both conditions without improving mean agreement.
6. **The original comparison mostly measured augmentation.** Going from `no-aug` to `aug` is worth 16 to 20 points of agreement and 11 to 13 points of accuracy. That change also quadruples the forward-pass count.
7. **The soft metric tracks confidence.** Label smoothing and weight decay raise it by 0.06 to 0.19 while lowering confidence. Minimum entropy lowers it. Flattening predictions can raise soft agreement even when every hard label stays the same.

**What this result rests on:**
- One architecture, one sample size, one augmentation family, 5 trials.
- The comparators are swept at only one or two strengths each. A finer label-smoothing sweep, or label smoothing combined with weight decay, might close the gap on clean data.
- Agreement is measured between two models' argmax predictions. The conclusion about churn does not depend on calibration.

### Compute: does ACT win on cost?

Measured against the two standard ways to cut churn:
- **Ensembles** cut churn but cost m× at prediction time.
- **Co-distillation** (Anil et al. 2018; Bhojanapalli et al. 2021) costs one model at prediction time.

The `aug` and ACT λ=0.5 (k=4) measurements repeat those above. All arms below make 4 forward passes per training step, like `aug` and `ACT`, except `ACT k=2`, which makes 2. The stated criterion was for ACT λ=0.5 to reach at least half of the ensemble's agreement gain at a quarter of the inference cost and beat co-distillation on agreement at matched accuracy.

Paired change vs `aug` (5 trials), in fractions, with training seconds per predictor averaged over both conditions:

| Arm | Inference | Train s | Clean Δacc | Clean Δagree | Noisy Δacc | Noisy Δagree |
|---|---|---|---|---|---|---|
| `ACT lam=0.5` (k=4) | 1× | 83 | −0.008 | +0.029 ± .008 | −0.000 | +0.033 ± .011 |
| `ACT k=2 lam=0.5` | 1× | 49 | −0.022 | +0.020 ± .015 | −0.012 | +0.043 ± .011 |
| co-distillation, 2 models × 2 views | 1× | 84 | −0.023 | +0.036 ± .009 | −0.006 | +0.049 ± .009 |
| ensemble of 4, 1 view each | 4× | 133 | −0.002 | **+0.096 ± .011** | +0.001 | **+0.111 ± .008** |

![Agreement gain vs training time](results/compute.png)

**ACT λ=0.5 fell short of half the ensemble gain.**
- ACT λ=0.5 gets 30% of the ensemble's agreement gain in both conditions, at a quarter of the prediction cost. The 50% bar was a round number.
- At similar training times and one inference pass, the mean agreement changes for co-distillation relative to ACT λ=0.5 were +0.7 points clean (not significant) and +1.6 ± 0.6 under noise. ACT averaged 0.6 to 1.6 points more accuracy. This comparison does not hold accuracy fixed.

The two methods trade off accuracy and agreement in these trials.
- Halving the views (`k=2`) keeps most of ACT's agreement gain in 58% of the training time, at some cost in clean accuracy.
- `train_mem_mb` records a change in MPS driver allocation between two snapshots. These snapshots cannot tell us which method needed the most memory during training.

The ensemble runs four sequential single-view models. It took longer than the other four-pass options. Rows are in `results/compute.csv` and the paired table in `results/compute_paired.csv`.

### Novelty

- **The training loss is not new.**
  - AugMix (Hendrycks et al., ICLR 2020) uses a clean image and two augmented views with a Jensen–Shannon consistency loss. [R-Drop](https://arxiv.org/abs/2106.14448) uses symmetric KL between dropout passes on the same input.
  - The Π-model (Laine & Aila 2017; Sajjadi et al. 2016) and UDA (Xie et al. 2020) use related consistency objectives for semi-supervised learning.
  - The k > 2 pairwise generalization and the symmetric KL are routine variations.
- **The churn literature has not, as far as I found, tested augmentation consistency.**
  - Bhojanapalli et al. (2021) list augmentation as a *source* of churn and reduce churn with minimum-entropy regularizers and co-distillation.
  - Bahri & Jiang (2021) use adaptive label smoothing.
  - Milani Fard et al. (2016) anchor a new model to an old one.
  - A search for consistency regularization evaluated as a churn reducer turned up nothing. Note that their churn is mostly across random seeds on the same data, while the agreement here is across disjoint samples (Turney's version).
- **The open question** is whether augmentation consistency improves agreement across training samples at comparable accuracy beyond what dropout consistency and other regularizers achieve. The tests above leave that open. A direct comparison would include
  - the same network and inputs with dropout masks shared across views or drawn afresh, plus repeated copies of a single view with fresh masks
  - a standard ResNet with full training, several sample sizes and a second dataset
  - separate validation data for tuning smoothing, ACT and co-distillation under a common accuracy constraint.

### What was wrong before

- **Every vision result was measured on training data.** The test set was "indices not used in either half", but the halves used all of them. The code then fell back to `indices[:300]`, which are model 1's own training images.
- **The baseline had no augmentation and a quarter of the compute.** It ran one unaugmented pass, against ACT's four augmented passes. So the claimed stability gain mixed augmentation with consistency. The change in views and compute accounts for most of the gain.
- **The README's numbers don't match the notebook's.** For example, the README reports 0.419 ± 0.034 where the notebook prints ± 0.065. The ± values were SDs over a few trials, not paired.
- **The code used one-directional KL**, while the README describes and shows symmetric KL.
- **The augmentations included a 90° rotation for CIFAR**, which is not label-preserving in practice: an upside-down horse is out of distribution. They also included additive noise on every view.
- **Noisy-label accuracy was scored against the corrupted labels.**
- **Negative tabular results were dropped from the README.** The notebook's bootstrap-consistency experiments on tabular data hurt both stability and accuracy and were not mentioned.
- **The "novel" framing ignored the closest prior art.** It omitted AugMix's supervised multi-view consistency loss and the churn literature that already measures this kind of stability.

### Reproduce

```
uv sync
make experiment   # CIFAR-10 via Hugging Face datasets; results/runs.csv; ~3 h on an M4 (MPS)
uv run python experiment.py --extra   # compute comparison -> results/compute.csv; ~2 h on an M4
make figures      # regenerate tables and plots after both CIFAR runs
uv run python contrasts.py  # paired intervals from saved runs, no training
make dct          # the dropout experiment in experiments/dct; ~20 min on 6 cores
make ci           # black, isort, flake8, pytest
```

Each run is cached by `joblib.Memory` in `cache/`, so an interrupted experiment resumes where it stopped.

### References

- Turney, P. (1995). Bias and the quantification of stability. *Machine Learning* 20: 23–33.
- Bishop, C. (1995). Training with noise is equivalent to Tikhonov regularization. *Neural Computation* 7(1).
- Hendrycks, D. et al. (2020). [AugMix](https://arxiv.org/abs/1912.02781). *ICLR*.
- Sajjadi, M., Javanmardi, M. & Tasdizen, T. (2016). Regularization with stochastic transformations and perturbations for deep semi-supervised learning. *NeurIPS*.
- Laine, S. & Aila, T. (2017). Temporal ensembling for semi-supervised learning. *ICLR*.
- Xie, Q. et al. (2020). Unsupervised data augmentation for consistency training. *NeurIPS*.
- Milani Fard, M. et al. (2016). Launch and iterate: reducing prediction churn. *NeurIPS*.
- Anil, R. et al. (2018). [Large scale distributed neural network training through online distillation](https://arxiv.org/abs/1804.03235). *ICLR*.
- Bhojanapalli, S. et al. (2021). [On the reproducibility of neural network predictions](https://arxiv.org/abs/2102.03349).
- Bahri, D. & Jiang, H. (2021). [Locally adaptive label smoothing for predictive churn](https://arxiv.org/abs/2102.05140). *ICML*.
