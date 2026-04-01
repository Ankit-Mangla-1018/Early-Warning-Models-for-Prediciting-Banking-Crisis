# Early Warning Models for Systemic Banking Crisis

**Research Internship Project** | Dept. of Economic Sciences, IIT Kanpur  
**Mentor:** Prof. Sanjiv Kumar | Jan 2024 – May 2024

---

## Overview

This project develops **Early Warning Models (EWMs)** to predict systemic banking crises using two complementary approaches:

1. **Signal-Based Model** — Univariate threshold-based indicators filtered by minimum Noise-to-Signal Ratio (NSR)
2. **Index-Based Regression Model** — Multivariate Probit regression using a Composite Index (CI) of leading indicators

The models are evaluated on historical crisis periods (2004–2022) and tested on the 2008 Global Financial Crisis (GFC) and the 2020 COVID-19 crisis.

---

## Key Results

| Model | Metric | Value |
|---|---|---|
| Probit Regression | Goodness-of-fit (RMSE) | 0.335 |
| Signal-Based | Prediction Accuracy | 74.53% |
| Signal-Based | 2008 GFC Forecast | ✅ Correctly predicted |
| Signal-Based | 2020 COVID-19 Forecast | ✅ Correctly predicted |

---

## Methodology

### 1. Crisis Dating & Data
- Historical crisis periods identified: **2004–2022**
- **33 macroeconomic variables** considered as candidate indicators
- Crisis classification based on the **Banking Sector Fragility (BSF) Index**

### 2. Signal-Based Model
- Each indicator evaluated using the **Noise-to-Signal Ratio (NSR)**:
  
  ```
  NSR = (False Alarms / Tranquil Periods) / (Correct Signals / Crisis Periods)
  ```

- **5 leading indicators** selected with minimum NSR
- Optimal threshold set per indicator to minimize NSR
- A **Composite Index (CI)** is constructed by averaging signals

### 3. Index-Based Probit Regression
- Multivariate **Probit Regression** model estimated:

  ```
  P(Crisis = 1 | X) = Φ(β₀ + β₁X₁ + ... + βₙXₙ)
  ```

- Inputs: the 5 selected leading indicators
- Output: Probability of entering a crisis state within the forecast horizon

### 4. Evaluation
- **RMSE** for in-sample goodness-of-fit
- **Prediction accuracy** for out-of-sample performance
- **Type I / Type II error** analysis

---

## Repository Structure

```
ewm-banking-crisis/
│
├── data/
│   ├── raw/                    # Raw macroeconomic data (not tracked by git)
│   └── processed/              # Cleaned and transformed data
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_based_model.ipynb
│   ├── 03_probit_regression.ipynb
│   └── 04_evaluation_results.ipynb
│
├── src/
│   ├── signal_based/
│   │   ├── nsr.py              # Noise-to-Signal Ratio computation
│   │   ├── composite_index.py  # Composite Index construction
│   │   └── signal_model.py     # Signal extraction & thresholding
│   │
│   ├── index_based/
│   │   ├── probit_model.py     # Probit regression model
│   │   └── crisis_probability.py
│   │
│   └── utils/
│       ├── data_loader.py      # Data loading & preprocessing
│       ├── bsf_index.py        # Banking Sector Fragility Index
│       └── evaluation.py       # Performance metrics
│
├── results/
│   ├── figures/                # Plots and visualizations
│   └── tables/                 # Output tables (NSR, coefficients, etc.)
│
├── references/
│   └── Lang_2018_EWM_Framework.pdf   # Key reference paper
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<your-username>/ewm-banking-crisis.git
cd ewm-banking-crisis
pip install -r requirements.txt
```

---

## Usage

Run notebooks in order:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Or run the signal-based model directly:

```bash
python src/signal_based/signal_model.py
```

---

## References

- **Lang, J.H., Peltonen, T.A., & Sarlin, P. (2018).** *A framework for early-warning modeling with an application to banks.* ECB Working Paper Series No. 2182.
- Kaminsky, G., Lizondo, S., & Reinhart, C.M. (1998). Leading indicators of currency crises. *IMF Staff Papers.*
- Demirgüç-Kunt, A. & Detragiache, E. (2000). Monitoring banking sector fragility. *World Bank Economic Review.*

---

## Acknowledgements

This research was conducted under the guidance of **Prof. Sanjiv Kumar**, Dept. of Economic Sciences, IIT Kanpur. A **Letter of Recommendation** was awarded upon completion.
