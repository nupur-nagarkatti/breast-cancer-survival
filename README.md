# Predicting breast cancer recurrence with survival analysis

**56% of patients in this trial never had a recurrence by the end of follow-up.** We don't know when, or whether, they will. Standard regression and classification handle that badly: they either drop these patients or pretend follow-up ended in a recurrence. Survival analysis treats these *censored* patients correctly.

This project uses data from a real clinical trial to show how large the bias is, then builds models that predict a **personal recurrence-free survival curve** for each patient.

![Individual predictions](figures/individual_curves.png)

## Data

German Breast Cancer Study Group 2 (GBSG2): 686 women with node-positive breast cancer, followed for recurrence-free survival for up to about 7 years. 299 recurrences, 387 censored. Features include age, menopausal status, tumour size and grade, number of positive lymph nodes, hormone receptor levels and hormone therapy.

## Results

### 1. Ignoring censoring gives badly wrong answers

| Method | Median recurrence-free survival |
|---|---|
| Drop censored patients | 646 days |
| Treat end of follow-up as a recurrence | 1,084 days |
| **Kaplan–Meier (handles censoring)** | **1,807 days** |

The naive methods understate median recurrence-free survival by **40–64%**. A model trained this way would tell patients their outlook is far worse than it is.

![Kaplan-Meier](figures/kaplan_meier.png)

### 2. Models (20 random 70/30 train/test splits)

| Model | C-index ↑ | Integrated Brier score ↓ |
|---|---|---|
| Cox proportional hazards | 0.661 ± 0.021 | 0.184 ± 0.009 |
| Random survival forest | **0.686 ± 0.015** | **0.179 ± 0.009** |

- **C-index:** among pairs of patients whose order of recurrence is known, how often the model ranks the higher-risk patient first. 0.5 is a coin flip.
- **Integrated Brier score:** squared error of the predicted survival curves over time, adjusted for censoring.

The forest is modestly better. A likely reason is that trees can capture non-linear effects and interactions that a Cox model with linear terms can't represent without extra terms.

### 3. What drives risk

Cox hazard ratios (fit on all patients): **tumour grade III** (HR 2.16 vs grade I), **each additional positive lymph node** (HR 1.05), and **hormone therapy** (HR 0.71, associated with about 29% lower hazard). These match well-known clinical prognostic factors. They are associations adjusted for the other covariates, not causal estimates.

![Feature importance](figures/feature_importance.png)

Full output: [`results.txt`](results.txt).

## The math

Let $T$ be the time to recurrence. The **survival function** is $S(t) = P(T > t)$, and the **hazard** is the instantaneous risk at time $t$ given survival so far:

$$h(t) = \lim_{\Delta t \to 0} \frac{P(t \le T < t + \Delta t \mid T \ge t)}{\Delta t}$$

**Kaplan–Meier.** At each event time $t_j$, with $d_j$ recurrences among $n_j$ patients still at risk,

$$\hat S(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)$$

A censored patient counts in the risk set $n_j$ until they leave follow-up, then drops out. They contribute exactly the information we have, "no recurrence up to here", and nothing more.

**Cox proportional hazards.** Assumes $h(t \mid x) = h_0(t)\, e^{\beta^\top x}$. Each covariate multiplies the hazard by a constant factor $e^{\beta_k}$, the hazard ratio. The baseline $h_0$ cancels out of the **partial likelihood**:

$$L(\beta) = \prod_{i:\ \text{event}} \frac{e^{\beta^\top x_i}}{\sum_{j \in R(t_i)} e^{\beta^\top x_j}}$$

where $R(t_i)$ is the set of patients still at risk at time $t_i$. In words: at each recurrence, how likely was it to be *this* patient, out of everyone still at risk? Censored patients appear in the denominators, which is how they contribute information.

**Random survival forest.** An ensemble of trees that split on the log-rank statistic, with a cumulative hazard estimate in each leaf. It makes no proportional-hazards assumption.

## Run it

```bash
pip install -r requirements.txt
python src/survival.py
```

The dataset ships with scikit-survival, so no download is needed. Runs in about a minute.

## References

- Schumacher et al., *Randomized 2×2 trial evaluating hormonal treatment and the duration of chemotherapy in node-positive breast cancer patients*, J Clin Oncol (1994), source of GBSG2
- Kaplan & Meier, *Nonparametric estimation from incomplete observations*, JASA (1958)
- Cox, *Regression models and life-tables*, JRSS-B (1972)
- Ishwaran et al., *Random survival forests*, Ann Appl Stat (2008)
