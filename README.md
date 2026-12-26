# TrialRisk 🧪

> **Predicting clinical trial termination at the moment of registration — before a single patient is enrolled.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6600?style=flat)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable-059669?style=flat)](https://shap.readthedocs.io)
[![Data](https://img.shields.io/badge/Data-ClinicalTrials.gov-0EA5E9?style=flat)](https://clinicaltrials.gov)
[![License](https://img.shields.io/badge/License-MIT-gray?style=flat)](LICENSE)

---

## The Problem

Clinical trial termination is a $50B+ annual problem. ~20% of all registered interventional trials are terminated before completion — wasting years of research, billions in funding, and most critically, patient participation in trials that produce no usable evidence.

Existing tools focus on *managing* active trials. **No tool predicts termination risk before the trial begins**, at registration time, when course-correction is still possible.

TrialRisk changes that.

---

## What It Does

TrialRisk trains a gradient-boosted model on 10,000 trials. The pipeline pulls real trials from the public ClinicalTrials.gov API (`data_pull.py`), but the run committed to this repository used the synthetic set from `generate_synthetic.py`. Given a trial's registration metadata (design, phase, sponsor, enrollment target, eligibility criteria), it outputs:

- **Risk Score (0–100)**: probability × 100 that the trial will be terminated
- **Risk Tier**: Low / Moderate / High / Critical
- **SHAP explanations**: the top factors driving the specific trial's risk

The key insight: **all features are available at time of registration** — the model is a forward-looking screen, not a retrospective audit.

---

## Novel Contributions

| What's new | Why it matters |
|---|---|
| Registration-time prediction | Intervene before waste occurs, not after |
| SHAP-powered per-trial explanations | Actionable, not just a black box score |
| Eligibility criteria complexity as a feature | Proxy for trial overdesign |
| Sponsor class × phase interaction | NIH early-phase and industry late-phase have different failure modes |
| Live scoring via NCT ID | Real-world utility, not just a notebook |

---

## Architecture

```
ClinicalTrials.gov API v2
         │
         ▼
  src/data_pull.py          ← Pulls TERMINATED + COMPLETED interventional trials
         │
         ▼
  src/features.py           ← 36 engineered features (phase, design, complexity, eligibility)
         │
         ▼
  src/model.py              ← XGBoost + 5-fold CV + SHAP explainability
         │
         ▼
  outputs/
    model.pkl               ← Trained artifact
    risk_scores.csv         ← Scored test set with risk tiers
    shap_beeswarm.png       ← Global feature impact
    shap_waterfall_*.png    ← Per-trial explanation
    roc_pr.png              ← ROC + Precision-Recall curves
    metrics.json            ← Evaluation summary
```

---

## Quickstart

```bash
# 1. Clone the repository
!git clone https://github.com/nkannan06/TrialRisk.git
%cd TrialRisk

 2. Install dependencies (make sure to include all necessary packages)
!pip install xgboost shap scikit-learn matplotlib pandas numpy requests -q

Optional: If you want to train the model locally or regenerate synthetic data, you might also run !python generate_synthetic.py and !python run_pipeline.py, but score_trial.py works with the pre-trained model stored in the repo.

# 3. Score a trial using its NCT ID
# Replace 'NCT04280705' with any desired trial NCT ID
!python score_trial.py NCT04280705

```

---

## Example Output

```
==================================================
Trial:      A Phase 3 Study of Drug X in Metastatic NSCLC
Status:     TERMINATED
Risk Score: 78.4/100  →  🔴 Critical

Top 5 risk drivers:
  phase_num                       ▲ increases risk  (SHAP=+0.412)
  log_enrollment                  ▲ increases risk  (SHAP=+0.287)
  is_industry                     ▼ reduces risk    (SHAP=-0.201)
  n_primary_outcomes              ▲ increases risk  (SHAP=+0.184)
  planned_duration_months         ▲ increases risk  (SHAP=+0.163)
==================================================
```

---

## Feature Engineering

36 features across 6 categories:

| Category | Features |
|---|---|
| **Phase** | `phase_num`, `is_early_phase` |
| **Sponsor** | `sponsor_code`, `is_industry`, `is_nih` |
| **Enrollment** | `log_enrollment`, `is_large_trial`, `enrollment_is_estimated` |
| **Design** | `masking_level`, `is_randomized`, `n_arms`, `intervention_model` |
| **Complexity** | `n_conditions`, `n_outcomes`, `n_countries`, `log_eligibility_len` |
| **Eligibility** | `min_age_years`, `accepts_healthy`, `includes_children`, `sex_all` |

---

## Model Performance

These are the numbers from the run committed to this repository, read off `roc_pr.png`:

| Metric | Value |
|---|---|
| Test AUC | 0.70 |
| Test Avg Precision | 0.48 |

CV AUC and Brier score are printed by `model.py` but no `metrics.json` is committed, so they are not reported here.

> **This run was trained on synthetic data**, generated by `generate_synthetic.py` (2,500 terminated and 7,500 completed trials, a 25% termination rate). The scores above describe the model's fit to that generator, not to real trials. No run against the ClinicalTrials.gov API is committed yet, so treat the numbers as a pipeline check rather than evidence of real-world performance.

---

## Why This Is Hard

- Class imbalance (25% termination rate in the synthetic set) handled via stratified splits
- Right-censoring: some "completed" trials may eventually be terminated
- Feature sparsity: many trials have missing enrollment or date fields
- Causal ambiguity: some features (e.g. `why_stopped`) can only be observed post-facto and are excluded

---

## Limitations & Future Work

- [ ] Train and evaluate on real ClinicalTrials.gov data, and replace the figures and metrics above with that run
- [ ] NLP on `brief_summary` and `eligibility_criteria` text (current model uses only length as proxy)
- [ ] Temporal validation: train on pre-2018 trials, test on 2019+ to avoid leakage
- [ ] Disease-area stratification: oncology vs. CNS vs. infectious disease have different base rates
- [ ] Streamlit dashboard for non-technical users
- [ ] Integration with ClinicalTrials.gov RSS feed for real-time screening

---

## Data

`data_pull.py` pulls from the public [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api) — no authentication required, freely available under NIH open data policy. The committed model and figures, however, come from `generate_synthetic.py`, whose output mirrors that schema but is not real trial data.

---

## License

MIT
