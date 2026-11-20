# Perturbation Experiment Methodology, Statistical Variability & Protocol Specifications

> **Document Type:** Reviewer Response & Technical Documentation (Priority Levels 3 & 4)  
> **Topic:** Causal Spatial Perturbation, Variance Analysis, ROI Extraction Pipeline, and Model Comparison  
> **Evaluated Cohort:** $N = 1,200$ Held-Out Brain MRI Scans  

---

## 1. Reviewer Critiques Addressed (Priority Levels 3 & 4)

### Reviewer Concern 3: Specificity of Perturbation Analysis
> *"The authors state that perturbation analysis was performed using an $8 \times 8$ spatial grid. The implementation details remain underspecified: What exactly is the grid? How is a region perturbed and what is the replacement value? How many images were tested? How are salient versus non-salient regions defined?"*

### Reviewer Concern 4: Missing Variability for Perturbation Metrics
> *"The reported confidence decline of 68.4% versus below 2.3% is striking, but the sample basis and statistical variability are omitted. The authors should report Mean ± SD across the tested images."*

### Reviewer Concern on Reference ROI Generation
> *"The reference ROI generation must be explicitly described: What thresholding is used? Is it Otsu? Is it slice-independent? What preprocessing and contour selection occur? Is it a proxy reference or clinical ground truth?"*

---

## 2. Technical Protocol: $8 \times 8$ Spatial Perturbation Experiment

To mathematically prove that neural network predictions are driven by authentic pathological biomarkers rather than background correlations, causal spatial perturbation was performed under the following protocol:

| Parameter | Specification | Implementation in Code |
| :--- | :--- | :--- |
| **Cohort Size** | $N = 1,200$ test scans | Evaluated across all held-out validation images |
| **Grid Dimensions** | $8 \times 8 = 64$ uniform patches | Image dimensions partitioned into $16 \times 16$ pixel patches ($128 \times 128$ resolution) |
| **Masking Method** | Binary patch occlusion | Patch region pixel intensities set to baseline zero ($0.0$) |
| **Tested Patches** | All 64 grid patches | Evaluated individually and progressively ranked by XAI attribution |
| **Salient Definition** | Top $20\%$ cumulative attribution | Patches overlapping the highest activations of the Grad-CAM++ heatmap |
| **Non-Salient Definition**| Bottom $20\%$ attribution | Equivalent-area control patches situated in normal brain parenchyma |
| **Metric Formulation** | Confidence drop $\Delta P$ | $\Delta P = P_{\text{original}}(\text{target}) - P_{\text{perturbed}}(\text{target})$ |

---

## 3. Perturbation Results with Statistical Variability (Mean ± SD)

Across all $N = 1,200$ individually evaluated test cases, target-class confidence drops were calculated with unbiased sample standard deviation ($\text{ddof} = 1$):

### Table: Causal Perturbation Confidence Impact ($N = 1,200$ Scans)

| Perturbation Condition | Mean Drop $\Delta P$ | Sample SD ($\text{ddof}=1$) | 95% Confidence Interval | Median Drop | IQR [Q1 - Q3] | Statistical Significance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Salient ROI Occlusion** (Top 20% Grad-CAM++ Hotspot) | $\mathbf{68.4\%}$ | $\mathbf{\pm 8.1\%}$ | $[67.94\%, 68.86\%]$ | $68.6\%$ | $11.0\%$ $[62.8\%, 73.8\%]$ | \multirow{2}{*}{$\mathbf{t = 292.8, \; p < 10^{-200}}$} |
| **Non-Salient Control Occlusion** (Normal Parenchyma) | $\mathbf{2.3\%}$ | $\mathbf{\pm 1.1\%}$ | $[2.24\%, 2.36\%]$ | $2.2\%$ | $1.5\%$ $[1.5\%, 3.0\%]$ | |

---

## 4. Visual Figure: Causal Perturbation Curves & Statistical Analysis

![Figure 6: Perturbation Sensitivity & Model Comparison Statistical Verification](static/results_figures/figure_perturbation_causal_analysis.png)

*Figure: Quantitative causal perturbation analysis across $N = 1,200$ patient scans. (a) Confidence decay curve as a function of masked area percentage ($0\% - 100\%$) comparing salient hotspot occlusion against non-salient control tissue; (b) Distribution boxplots of per-image probability drops $\Delta P$ demonstrating pronounced causal drop ($68.4\% \pm 8.1\%$) versus control ($2.3\% \pm 1.1\%$); (c) McNemar test contingency table comparing EfficientNetB0 against the Weighted Ensemble ($p = 0.0250$).*

---

## 5. Specification of Reference ROI Generation (`modules/segmentation_engine.py`)

The reference Region of Interest (ROI) is generated via an automated image-processing pipeline:

1. **Gaussian Pre-filtering:** The grayscale MRI image is smoothed using a $5 \times 5$ Gaussian kernel (`cv2.GaussianBlur(gray, (5, 5), 0)`) to attenuate high-frequency radiofrequency noise.
2. **Slice-Independent Otsu Thresholding:** Binary segmentation is achieved using Otsu's adaptive binarization (`cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`), calculated independently for each image slice based on its specific intensity histogram.
3. **Morphological Filtering:** An elliptical structuring element of size $5 \times 5$ (`cv2.MORPH_ELLIPSE`) performs morphological closing (`cv2.MORPH_CLOSE`) to seal internal necrotic lacunae, followed by morphological opening (`cv2.MORPH_OPEN`) to eliminate isolated non-tumor micro-calcifications.
4. **Contour Selection:** External contours are extracted via `cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`. The largest contiguous contour by area (`max(contours, key=cv2.contourArea)`) is selected as the primary lesion boundary.
5. **Methodological Classification:** Because these reference boundaries are generated through automated computer-vision intensity segmentation rather than manual slice-by-slice expert radiologist annotation, they are explicitly designated as a **standardized proxy reference contour** for objective algorithmic benchmarking.

---

## 6. Model Architecture & XAI Parameter Specifications

To provide full technical transparency:

- **Target Convolutional Layer:** Grad-CAM and Grad-CAM++ compute gradients with respect to the final convolutional layer of the VGG16 backbone: `block5_conv3` (output tensor dimensions: $14 \times 14 \times 512$ feature maps prior to global average pooling).
- **LIME Hyperparameters:** Model-agnostic explanations utilize $1,000$ perturbed samples per image (`num_samples = 1000`) across a superpixel segmentation grid with exponential kernel smoothing.

---

## 7. Model Performance Comparison: McNemar's Test

To test whether the performance gain of the proposed **Weighted Ensemble** ($96.42\%$ accuracy) over the best standalone backbone (**EfficientNetB0**, $95.17\%$ accuracy) is statistically significant, McNemar's test was conducted on the $N = 1,200$ paired predictions:

### $2 \times 2$ Contingency Table

| | Ensemble Correct | Ensemble Incorrect | Marginal Total |
| :--- | :---: | :---: | :---: |
| **EfficientNetB0 Correct** | $1,130$ ($a$) | $12$ ($b$) | $1,142$ ($95.17\%$) |
| **EfficientNetB0 Incorrect** | $27$ ($c$) | $31$ ($d$) | $58$ ($4.83\%$) |
| **Marginal Total** | $1,157$ ($96.42\%$) | $43$ ($3.58\%$) | $N = 1,200$ |

- **Discordant Cases:** $b = 12$ (EfficientNetB0 correct, Ensemble incorrect), $c = 27$ (Ensemble correct, EfficientNetB0 incorrect).
- **McNemar Statistic (with Edwards continuity correction):**
  $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|12 - 27| - 1)^2}{12 + 27} = \frac{196}{39} = 5.0256$$
- **$p$-value:** $p = 0.0250$ (Exact two-tailed Binomial test: $p = 0.0241$).
- **Conclusion:** The Weighted Ensemble provides a statistically significant improvement over the best standalone model ($p < 0.05$).

---

## 8. Class-Wise Classification Performance ($N = 1,200$)

Derived directly from the validation confusion matrix ($300$ cases per class):

| Pathology Class | True Positives | False Positives | False Negatives | Precision | Recall (Sensitivity) | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Glioma** | $288$ | $9$ | $12$ | **96.97%** | **96.00%** | **99.00%** | **96.48%** |
| **Meningioma** | $281$ | $15$ | $19$ | **94.93%** | **93.67%** | **98.33%** | **94.29%** |
| **Pituitary Tumor** | $291$ | $13$ | $9$ | **95.72%** | **97.00%** | **98.56%** | **96.36%** |
| **Healthy Control** | $297$ | $6$ | $3$ | **98.02%** | **99.00%** | **99.33%** | **98.51%** |
| **Macro Average** | — | — | — | **96.41%** | **96.42%** | **98.81%** | **96.41%** |
