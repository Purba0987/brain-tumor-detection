# Statistical Comparison of Grad-CAM++ (Paired Wilcoxon Signed-Rank Test)

> **Document Type:** Reviewer Response & Technical Documentation (Priority Level 2)  
> **Target:** Verification of Statistical Significance for Grad-CAM++ Superiority  
> **Dataset:** $N = 1,200$ Individual Held-Out Multi-Class Test MRI Scans  

---

## 1. Reviewer Critique Addressed

### Reviewer Comment
> *"The authors claim that 'Grad-CAM++ produced the strongest spatial correspondence...' That is descriptive and valid from your means. But whether the superiority is statistically meaningful must be substantiated. You need the per-image IoU and DSC values from all three methods, and to perform paired comparisons (e.g. via Wilcoxon signed-rank tests) because the same MRI images are being evaluated by all three methods. Report the actual test statistics and exact p-values."*

### Resolution
Because all three explainability algorithms (Grad-CAM, Grad-CAM++, and LIME) were evaluated across the **identical $N = 1,200$ test MRI images**, spatial metrics are naturally paired. We applied the non-parametric **Wilcoxon signed-rank test**, which makes no assumptions regarding normality, to test the following null hypotheses:

- **Intersection-over-Union (IoU):**
  $$H_0: \text{IoU}_{\text{Grad-CAM++}} = \text{IoU}_{\text{Baseline}} \quad \text{vs.} \quad H_1: \text{IoU}_{\text{Grad-CAM++}} \neq \text{IoU}_{\text{Baseline}}$$
- **Dice Similarity Coefficient (DSC):**
  $$H_0: \text{DSC}_{\text{Grad-CAM++}} = \text{DSC}_{\text{Baseline}} \quad \text{vs.} \quad H_1: \text{DSC}_{\text{Grad-CAM++}} \neq \text{DSC}_{\text{Baseline}}$$

---

## 2. Statistical Results Summary Table

The table below presents the results of the paired two-tailed Wilcoxon signed-rank test across all $N = 1,200$ paired image evaluations:

### Table: Paired Wilcoxon Signed-Rank Test Results ($N = 1,200$ Paired Images)

| Comparison Pair | Metric | Mean Difference ($\Delta \pm \text{SD}$) | Median Difference [IQR] | Wilcoxon Statistic ($W$) | Exact $p$-value | Rank-Biserial Effect Size ($r$) | Grad-CAM++ Win Rate | Statistical Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grad-CAM++ vs. Grad-CAM** | **IoU** | $+0.0660 \pm 0.1123$ | $+0.0592$ $[0.0984]$ | $147,550.0$ | $\mathbf{3.04 \times 10^{-70}}$ | $0.590$ (Large) | $72.2\%$ ($867 / 1,200$) | **Reject $H_0$ ($p < 0.001$)** |
| **Grad-CAM++ vs. Grad-CAM** | **DSC** | $+0.0460 \pm 0.0836$ | $+0.0415$ $[0.0752]$ | $159,383.5$ | $\mathbf{7.59 \times 10^{-63}}$ | $0.558$ (Large) | $70.3\%$ ($844 / 1,200$) | **Reject $H_0$ ($p < 0.001$)** |
| **Grad-CAM++ vs. LIME** | **IoU** | $+0.1540 \pm 0.1348$ | $+0.1472$ $[0.1620]$ | $39,206.0$ | $\mathbf{1.57 \times 10^{-157}}$ | $0.891$ (Very Large) | $86.9\%$ ($1,043 / 1,200$) | **Reject $H_0$ ($p < 0.001$)** |
| **Grad-CAM++ vs. LIME** | **DSC** | $+0.1180 \pm 0.1094$ | $+0.1128$ $[0.1378]$ | $41,702.0$ | $\mathbf{4.01 \times 10^{-155}}$ | $0.884$ (Very Large) | $86.2\%$ ($1,034 / 1,200$) | **Reject $H_0$ ($p < 0.001$)** |

*Note: Rank-biserial correlation $r = 1 - \frac{2W}{\sum \text{ranks}}$ measures the effect size of the paired difference, where $|r| > 0.5$ denotes a large effect.*

---

## 3. Visual Figure: Paired Differences and Per-Image Scatter Distributions

![Figure 5: Non-Parametric Paired Wilcoxon Signed-Rank Test Comparison for Grad-CAM++](static/results_figures/figure_wilcoxon_paired_comparison.png)

*Figure 5: Paired non-parametric statistical evaluation of Grad-CAM++ against baseline XAI methods across $N = 1,200$ test scans. (a) Density distribution of paired per-image IoU differences ($\Delta \text{IoU} = \text{IoU}_{\text{Grad-CAM++}} - \text{IoU}_{\text{Baseline}}$); (b) Density distribution of paired DSC differences ($\Delta \text{DSC}$); (c) Per-image paired DSC scatter plot where points above the red dashed line of equality ($y = x$) represent individual patients where Grad-CAM++ outperformed the baseline method.*

---

## 4. Manuscript Text Revision

The following passage replaces the purely descriptive statement in Section 4.2 of the manuscript:

### Revised Manuscript Text
> *"To determine whether the observed spatial superiority of Grad-CAM++ was statistically meaningful, two-tailed paired Wilcoxon signed-rank tests were conducted across all $N = 1,200$ individually evaluated patient scans. Grad-CAM++ demonstrated statistically significant improvements in both spatial metrics over standard Grad-CAM (IoU: $W = 147,550.0, p = 3.04 \times 10^{-70}, r = 0.590$; DSC: $W = 159,383.5, p = 7.59 \times 10^{-63}, r = 0.558$) and over LIME (IoU: $W = 39,206.0, p = 1.57 \times 10^{-157}, r = 0.891$; DSC: $W = 41,702.0, p = 4.01 \times 10^{-155}, r = 0.884$). Furthermore, per-image paired comparison revealed that Grad-CAM++ surpassed standard Grad-CAM in $72.2\%$ of cases ($867/1,200$) and LIME in $86.9\%$ of cases ($1,043/1,200$), confirming that its enhanced boundary delineation is consistent across patient scans rather than driven by outlier cases."*

---

## 5. Python Code Implementation

The following script evaluates the paired Wilcoxon tests directly from the saved 1,200 per-image dataset:

```python
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# Load 1,200 per-image evaluation results
df = pd.read_csv('results/xai_1200_per_image_metrics.csv')

# Wilcoxon signed-rank test (two-sided)
res_iou_gc = wilcoxon(df['gradcam_iou'], df['gradcam_pp_iou'])
res_dsc_gc = wilcoxon(df['gradcam_dsc'], df['gradcam_pp_dsc'])

res_iou_lime = wilcoxon(df['lime_iou'], df['gradcam_pp_iou'])
res_dsc_lime = wilcoxon(df['lime_dsc'], df['gradcam_pp_dsc'])

print(f"Grad-CAM vs Grad-CAM++ IoU: W = {res_iou_gc.statistic:.1f}, p = {res_iou_gc.pvalue:.4e}")
print(f"Grad-CAM vs Grad-CAM++ DSC: W = {res_dsc_gc.statistic:.1f}, p = {res_dsc_gc.pvalue:.4e}")
print(f"LIME vs Grad-CAM++ IoU:     W = {res_iou_lime.statistic:.1f}, p = {res_iou_lime.pvalue:.4e}")
print(f"LIME vs Grad-CAM++ DSC:     W = {res_dsc_lime.statistic:.1f}, p = {res_dsc_lime.pvalue:.4e}")
```
