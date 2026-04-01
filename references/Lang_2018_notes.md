# Research Notes: Lang, Peltonen & Sarlin (2018)

> **Full citation:** Lang, J.H., Peltonen, T.A., & Sarlin, P. (2018). *A framework for early-warning modeling with an application to banks.* ECB Working Paper Series No. 2182.

---

## Why This Paper Matters for Our Project

This paper provides the **theoretical backbone** for our modeling choices. It introduces a structured 3-stage framework (Pre-modeling → Modeling → Post-modeling) that we follow when building both the signal-based and probit regression models.

---

## The Conceptual Framework (Figure 1)

The paper organizes EWM construction into three sequential stages:

### Stage 1 — Pre-Modeling: Aim & Objective
Three sub-decisions:
- **Modeling purpose**: Ex-post (explain past) vs. Ex-ante (predict future) → *We choose ex-ante*
- **Forecast horizon**: We use **1–8 quarters** ahead of distress
- **Events, indicators & sample**: Crisis dates, indicator selection, entity coverage

### Stage 2 — Modeling: Estimation & Evaluation
Four sub-decisions:
- **Evaluation criterion**: NSR (our signal model) or Loss function / RMSE (our probit model)
- **Modeling technique**: Signal extraction (univariate) + Probit regression (multivariate)
- **Model selection**: NSR minimization for indicator selection; standard MLE for probit
- **Evaluation exercise**: In-sample fit + out-of-sample testing on 2008 GFC & 2020 COVID

### Stage 3 — Post-Modeling: Transformation & Visualization
- **Policy dimensions**: Cross-sectional (which indicators signal?) + cyclical (timing)
- **Visualization**: Composite Index plot, probability time series, indicator heatmaps

---

## Key Methodological Concepts

### Noise-to-Signal Ratio (NSR)
From Kaminsky et al. (1998), refined in this paper:

```
NSR = Type II Error Rate / (1 - Type I Error Rate)
    = [FP / (FP + TN)] / [TP / (TP + FN)]
```

- **NSR < 1** → indicator is useful (signal exceeds noise)
- **NSR = 0** → perfect indicator
- **NSR ≥ 1** → indicator adds no value over random guessing

We select the **5 indicators with the lowest NSR** from 33 candidates.

### The Policymaker's Loss Function (Section 3.1)
The paper proposes a weighted loss:

```
L(μ, τ) = μ · P₁ · T1(τ) + (1 − μ) · P₂ · T2(τ)
```

Where:
- `μ` = policymaker's preference weight for missing crises (they use μ = 0.9)
- `P₁` = unconditional probability of pre-crisis
- `T1`, `T2` = Type I and Type II error rates at threshold τ

**Relative Usefulness:**
```
Ur(μ, τ) = Ua / min[μP₁, (1−μ)P₂]
```

*Note for our project:* We use RMSE as our primary goodness-of-fit metric for the probit model (achieving **RMSE = 0.335**), which is simpler and more interpretable for our macro-country level application vs. the bank-level setting in Lang et al.

### Logistic LASSO with Cross-Validation (Section 3.2)
Lang et al. propose combining:
- **L1 regularization** (LASSO) for automatic variable selection
- **K-fold cross-validation** to set the penalty parameter λ
- Result: A parsimonious model with **11 risk drivers** for EU banks

*Relevance to our work:* We use a similar parsimony principle — selecting only the top 5 NSR indicators rather than including all 33, which reduces overfitting and improves interpretability.

### Recursive Out-of-Sample Evaluation (Section 3.3)
The paper advocates **real-time recursive estimation** — at each time t, the model is re-estimated using only data available up to t−1, mimicking how a policymaker would actually use the model.

*We apply this logic when testing on the 2008 GFC and 2020 COVID crises.*

---

## Dataset Details (Section 4.1)

| Feature | Lang et al. (2018) | Our Project |
|---|---|---|
| Unit of analysis | EU bank (micro) | Country-level (macro) |
| Sample period | 1999Q1–2014Q4 | 2004–2022 |
| Number of entities | 625 EU banks | — |
| Number of indicators | 175 bank-specific + macro | 33 macro variables |
| Crisis definition | State aid, mergers, defaults | BSF Index |
| Model | Logistic LASSO | Probit Regression |
| Key metric | Relative Usefulness | RMSE / Prediction Accuracy |

---

## Variables Selected in Lang et al.'s Optimal Model

Their final 11-variable model includes:

**Bank-specific:**
- Tangible equity / Total assets *(leverage)*
- Interest expenses / Total liabilities *(funding cost)*
- NPL reserves / Total assets *(credit risk proxy)*

**Banking-sector:**
- Financial assets / GDP
- Loans / Deposits (1-year change)
- Mortgages / Loans (1-year change)
- Issued debt / Total liabilities (1-year change)

**Macro-financial:**
- Total credit / GDP (3-year change) ← **credit boom indicator**
- House price gap (HP-filtered)
- MIP International Investment Position
- 10-year government bond yield (1-year change)

*Several of these macro-financial variables overlap with our 33-indicator candidate set.*

---

## Performance Benchmarks from the Paper

| Metric | In-sample | Out-of-sample (constant spec) |
|---|---|---|
| AUROC | 0.847 | — |
| Relative Usefulness | 0.533 | 0.346 |
| NSR | 0.352 | 0.320 |
| Type I Error | 16.7% | 31.0% |
| Type II Error | 29.3% | 22.1% |

*Our results (74.53% accuracy, RMSE 0.335) are competitive given the simpler country-level setup.*

---

## Additional References from the Paper

| Paper | Key Contribution |
|---|---|
| Kaminsky et al. (1998) | Introduced NSR and the signaling approach |
| Demirgüç-Kunt & Detragiache (2000) | Multivariate logit for banking crises |
| Alessi & Detken (2011) | Relative usefulness measure |
| Sarlin (2013b) | Loss function for EWM evaluation |
| Borio & Drehmann (2009) | Credit and asset price imbalances |
| Betz et al. (2014) | Bank distress prediction, EU dataset |
| Tibshirani (1996) | LASSO regression |

---

## Notes for Future Extensions

- [ ] Implement the **policymaker's loss function** as an alternative to RMSE
- [ ] Try **logistic LASSO** with cross-validation (as in Section 3.2)
- [ ] Add **recursive out-of-sample** evaluation loop (Section 3.3)
- [ ] Decompose composite index contributions by risk category (Section 3.4)
- [ ] Extend to a panel of countries for cross-sectional analysis
