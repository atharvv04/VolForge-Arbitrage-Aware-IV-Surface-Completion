# VolForge: Arbitrage-Aware IV Surface Completion

Hybrid Quant + ML pipeline for reconstructing sparse implied volatility (IV) surfaces from option market data.

Built for the **National Quant Finance Olympiad 2026**. This project treats the task as **surface completion**, not plain tabular regression: first recover the same-date local geometry of the IV surface from observable anchors, then let machine learning learn only the remaining correction. This design makes the model both financially intuitive and statistically efficient.

---

## Overview

In options markets, implied volatility varies across **strike**, **maturity**, **option type**, and **market regime**, forming what traders call the **IV surface**. In practice, this surface is sparse because many contracts do not trade on every date, leaving holes that need to be filled.

This repository contains my full solution for reconstructing those missing IV values using a **hybrid quant + machine learning approach**:

- **Stage 1:** Same-date local prior from observable IV anchors
- **Stage 2:** Residual learning with Ridge regression
- **Stage 3:** Regime-aware and date-level features
- **Post-processing:** Arbitrage-aware corrections for financial sanity

The final system was designed not only to score well, but to produce a surface that behaves like a plausible options surface a quant would trust. That framing also appears in the methodology and presentation materials.

---

## Problem Statement

The task is to predict missing implied volatilities in a sparse option surface across:

- **date**
- **moneyness**
- **maturity**
- **option type**

Rather than modeling this as generic regression, I reframed it as **sparse IV surface completion**. The goal is to reconstruct a surface that is both:

- **accurate**
- **financially consistent**

This exact framing is emphasized in both the one-page methodology and the final presentation.

---

## Core Idea

The key design choice was:

> **Use observable same-date structure first, then let ML learn only the remaining correction.**

Why this works:

- Pure surface fitting is interpretable, but can be too rigid across dates, wings, and maturities.
- Pure machine learning is flexible, but may ignore strong same-date geometry and overfit sparse regions.
- A hybrid model combines the best of both:
  - local geometric structure from observable anchors
  - flexible residual correction from ML

This rationale is also the main argument in the presentation's “Why a Hybrid Quant + ML Approach?” section.

---

## Methodology

## 1) Same-Date Local Prior

For each date, the model uses only rows with observed IV as **anchors**. IV is first converted into **total variance**:

$$
w = \sigma^2 \tau
$$

where $\sigma = IV / 100$. The local prior is then estimated using **inverse-distance weighting (IDW)** in the space of:

- **log-moneyness**
- **sqrt(tau)**

This allows the model to preserve the local smile shape and term-structure geometry better than a global average or a naive grouped statistic. In addition, the pipeline extracts same-date local features such as:

- prior IV
- nearest-anchor IV
- nearest-anchor distance
- anchor count
- opposite-type counterpart IV when available

This is implemented directly in `solution.py` through the local-prior functions and described in the methodology PDF.

## 2) Residual Learning

Instead of predicting IV directly, the model predicts:

$$
r = IV_{observed} - IV_{prior}
$$

This makes the learning problem much easier because the same-date prior already explains most of the surface shape. The machine learning model only needs to learn the systematic correction on top of that prior.

The final residual model is a **Ridge regression** with:

- `alpha = 0.01`

This choice was made for stability, reproducibility, and portability. The code explicitly notes that the local prior does most of the heavy lifting, while Ridge learns a stable residual correction.

## 3) Regime-Aware and Date-Level Features

For each date, the model computes observable summaries from known IV rows only, including:

- ATM IV
- 1M–6M term slope
- skew proxy
- IV dispersion
- mean IV
- anchor count

It also includes lagged and historical summaries such as:

- previous ATM IV
- short moving averages
- lagged slope
- recent spot-return volatility

From these, a continuous **regime score** and a **3-bucket regime label** are constructed to help the model adapt across calm, normal, and turbulent market states. This regime-aware logic is both described in the methodology and implemented in the feature-engineering pipeline.

## 4) Feature Engineering

The model uses a mix of raw, transformed, interaction, and date-derived features, including:

- `spot`
- `strike`
- `moneyness`
- `tau`
- `maturity_days`
- maturity encoding
- option-type encoding
- `log_moneyness`
- `log_moneyness^2`
- `sqrt_tau`
- `log_tau`
- `1 / tau`
- moneyness–tau interaction
- option-type interaction terms
- prior-based local features
- date-level observed summaries
- lagged historical features
- regime score and regime label
- cyclical weekday features
- month

All of these are visible in the `MODEL_FEATURES` list in `solution.py`.

---

## Arbitrage-Aware Design

A major goal of this project was not just predictive accuracy, but also producing a surface with sensible financial behavior.

### 1) Calendar Monotonicity
The model enforces **non-decreasing total variance across maturities** using **isotonic regression** on total variance for each:

- `(date, strike, option_type)`

This is implemented directly in post-processing.

### 2) Put-Call Consistency
Put-call parity consistency is encouraged in two ways:

- a **counterpart IV feature** during modeling
- a **soft reconciliation step** for jointly unknown call/put pairs after prediction

This is a practical compromise that improves consistency without forcing an overly rigid surface.

### 3) Butterfly Positivity
Butterfly positivity is **not hard-enforced**, but is encouraged indirectly through:

- same-date local smoothing in total-variance space
- Ridge regularization
- structure-aware prediction rather than noisy pointwise regression

This design choice is clearly stated in the methodology and presentation.

---

## Validation Logic

Validation respects **time ordering**, which is critical in market-style problems.

The pipeline supports offline pseudo-test validation using:

```bash
python solution.py --validate
````

What this does:

* holds out the **last 12 training dates** as a pseudo-test set
* masks a subset of observed rows to mimic the real test missingness pattern by:

  * maturity
  * option type
* trains only on earlier dates
* evaluates **RMSE** only on the masked rows
* writes validation outputs to the configured validation directory

This logic is implemented in `run_validation()` and the argument parser in `solution.py`.  

### Validation Command

```bash
python solution.py --validate
```

### Optional Arguments

```bash
python solution.py --data-dir data --output submission.csv --validate --validation-dir validation_outputs
```

---

## Results

According to the methodology document, the best validated configuration achieved:

* **Overall RMSE = 0.6901**
* strongest performance in **2M maturity: 0.5639**
* strongest performance **near ATM**
* largest remaining errors in:

  * the **wings**
  * the **longest maturity**

This pattern is also reflected in the presentation, including the error heatmap slide, which highlights higher errors in the wings and 6M region.  

The methodology also reports that the final prediction distribution was realistic:

* mean: **20.62**
* standard deviation: **4.32**
* range: **12.96 to 35.20**



---

## Repository Structure

```text
VolForge-Arbitrage-Aware-IV-Surface-Completion/
├── README.md
├── requirements.txt
├── solution.py
├── Methodology.pdf
├── submission.csv
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── assets/
│   ├── Final_PPT.pptx
│   └── Manim_IV_Surface_Animation.mp4
```

---

## Files Included

### `solution.py`

Full end-to-end pipeline for:

* loading data
* building same-date priors
* generating date-level and regime features
* training the residual model
* enforcing post-processing constraints
* writing `submission.csv`
* running offline pseudo-test validation



### `Methodology.pdf`

One-page summary of the final modeling approach, results, and arbitrage-aware design. 

### `submission.csv`

Final competition submission generated by the model.

### `data/`

Competition dataset files used by the pipeline:

* `train.csv`
* `test.csv`
* `sample_submission.csv`

### `assets/Final_PPT.pptx`

The final presentation used to explain the approach during the competition. The slides cover problem framing, hybrid quant + ML motivation, methodology, arbitrage-aware design, validation, results, limitations, and future work. 

### `assets/Manim_IV_Surface_Animation.mp4`

A visual animation explaining the methodology. I created this **myself using Manim** to make the pipeline easier to understand visually and to present the logic of the solution more clearly.

---

## Installation

Create a virtual environment if you want, then install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

From the repository root:

### Generate the final submission

```bash
python solution.py --data-dir data --output submission.csv
```

If your CSV files are in the root directory instead of `data/`, then simply run:

```bash
python solution.py
```

### Run validation and generate the submission

```bash
python solution.py --validate
```

### Run validation with explicit paths

```bash
python solution.py --data-dir data --output submission.csv --validate --validation-dir validation_outputs
```

---

## Expected Outputs

### Default run

Writes:

* `submission.csv`

### Validation run

Writes:

* `submission.csv`
* `validation_outputs/validation_metrics.csv`
* `validation_outputs/validation_scored_rows.csv`

The script also prints summary statistics and validation metrics to the console. 

---

## Why This Submission Stands Out

This project stands out because it is not just a leaderboard-oriented black box. It is structured around a clear quant intuition:

* reframing the task as **surface completion**
* using **same-date geometry** first
* letting ML learn only the **residual correction**
* using **regime-aware features**
* respecting **time ordering** in validation
* applying **arbitrage-aware post-processing**

This exact framing is also emphasized in the final presentation summary. 

---

## Limitations

The remaining errors are concentrated where the problem is naturally hardest:

* deep wings
* longer maturities
* sparse neighborhoods with fewer nearby anchors

These errors make intuitive sense in a real options-market setting because local uncertainty is highest in those regions. This is explicitly discussed in the presentation's results section. 

---

## Future Improvements

Some natural extensions mentioned in the presentation include:

* SVI / SABR-inspired parametric residual structure
* regime-specific models
* stronger convexity / butterfly constraints
* Gaussian-process or constrained surface smoothing



---

## Presentation and Visual Explanation

In addition to the code and write-up, this repository includes:

* the **final presentation** used during the competition
* a **Manim animation** that I created myself to explain the methodology visually

The presentation walks through the problem framing, hybrid modeling rationale, methodology, arbitrage-aware design, validation logic, results, and future directions. The animation was built to make the modeling pipeline easier to understand visually and communicate the core idea more clearly than static text alone. 

---

## Author

**Atharv Bhatt**  
*Rank 5 -  National Quant Finance Olympiad 2026*