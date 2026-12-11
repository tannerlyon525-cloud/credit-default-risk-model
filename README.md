# Credit default risk: from probability of default to a lending decision
### A scorecard vs. gradient-boosting study on 30,000 credit card accounts
**Tanner Lyon, UC Berkeley** · Personal project · Python (pandas, scikit-learn, LightGBM, SHAP)

## Business takeaway
**A model is only worth what it changes in the decision.** On a held-out test set of 6,000 accounts, LightGBM ranks risk better than a traditional WoE logistic scorecard (**AUC 0.790 vs 0.771**, KS **0.447 vs 0.424**; paired bootstrap 95% CI for the AUC gain **+0.013 to +0.025**). Both models are well calibrated, so their PDs can be used directly in an expected-loss calculation: LightGBM's predicted portfolio loss (NT$91.39M) is within 0.02% of the realised loss under the same LGD/EAD assumptions (NT$91.41M).

Under stated assumptions (LGD 75%, CCF 50%, net margin 10% of exposure), the profit-maximising cutoff, **chosen on the validation set**, is **approve if PD ≤ 11.5%**. On the test set that approves **33.1%** of accounts with a **7.0%** bad rate and earns **NT$14.8M**, versus a **NT$37.7M loss** from approving everyone. The data-chosen cutoff lands next to the theoretical break-even PD, margin / (margin + LGD) = **11.8%**. LightGBM's profit edge over the scorecard at their own cutoffs is **NT$2.4M**, but its 95% bootstrap CI (**−NT$0.3M to +NT$5.2M**) includes zero, so the money case for the more complex model is suggestive, not proven.

![Approval-threshold profit curve](figures/05_profit_curve.png)

## Research question and data
Can 6 months of repayment behaviour predict next-month credit card default, and how should a lender turn that prediction into an approval cutoff?

- **Dataset:** [UCI Machine Learning Repository: Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh, I-Cheng, 2009; DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H)). **License: CC BY 4.0.** Original study: Yeh & Lien (2009), *Expert Systems with Applications* 36(2).
- **Sample:** 30,000 card holders at a Taiwanese bank. Monthly repayment status, statement balance and payment amount for April–September 2005, plus credit line and demographics. **Target:** default payment in October 2005. **6,636 defaults (22.12%)**. No missing values; amounts in New Taiwan dollars (NT$).
- **Raw data is not committed.** `scripts/download_data.py` fetches the file from UCI and verifies its SHA-256 checksum.
- **Split:** stratified **60/20/20** train/validation/test (18,000 / 6,000 / 6,000; seed 42). Train fits the binning and models; validation is used for early stopping, model selection and the business cutoff; **test is used once** for the reported numbers.

## Method
1. **EDA** (`notebooks/01_eda.ipynb`, `figures/01_eda_default_drivers.png`). Being 1 month late in September is associated with a 33.9% October default rate, versus 12.8% for revolving accounts and 16.8% for accounts paid in full. Default falls steadily with the credit line (35.8% in the lowest line decile, 11.9% in the highest).
2. **Feature engineering without leakage** (`src/credit_risk/features.py`). 24 features, each a deterministic function of one customer's own April–September history: delinquency (max/count/trend), utilisation (balance / line), payment ratio (payment / prior bill), zero-payment months, etc. No feature uses the target, other customers' data or full-sample statistics; a test proves that shuffling the target or demographic columns leaves features unchanged and that one row engineered alone equals the same row in the full frame. **SEX, EDUCATION, MARRIAGE and AGE are excluded from both models** and used only for the fairness audit.
3. **Scorecard baseline** (`woe.py`, `scorecard.py`). Weight-of-Evidence binning fitted on train only (≤ 8 quantile bins, ≥ 5% of accounts per bin, monotone bad rates enforced for continuous features). Feature selection: IV ≥ 0.02 → drop WoE correlations above 0.7 → drop wrong-sign coefficients. **13 features** enter an L2 logistic regression. Scores are scaled to **600 points at 50:1 good:bad odds, 20 points to double the odds** (`results/scorecard_points.csv`).
4. **LightGBM challenger** (`gbm.py`). Six-point grid over leaves and min-child size with early stopping on validation AUC. Best: 15 leaves, min 200 per leaf, learning rate 0.03, 97 trees. Stability check: 5-fold CV AUC on train **0.786 ± 0.006**.
5. **Evaluation** (`metrics.py`). AUC, Gini (= 2·AUC − 1), KS, PR-AUC, Brier score, decile calibration and expected calibration error (ECE), bootstrap CIs (1,000 resamples), confusion matrix at the business cutoff.
6. **Business layer** (`business.py`). EL = PD × LGD × EAD, with **EAD = drawn balance + CCF × undrawn line**. Approving a good account earns margin × EAD; approving a defaulter loses LGD × EAD; declining earns nothing. Sweep PD cutoffs from 1% to 100% on validation, pick the profit-maximising one, report it on test. Sensitivity grid: LGD 45/75/90% × margin 5/10/15%.
7. **Explainability and fairness** (`explain.py`, `fairness.py`). SHAP TreeExplainer on the test set, plus adverse-action style "top reasons" for an individual. Group approval rates, default rates, within-group AUC and adverse impact ratios by sex, age band, education and marital status.

## Results
| Model (test set, n = 6,000) | AUC | Gini | KS | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Scorecard (WoE logistic, 13 features) | 0.771 | 0.542 | 0.424 | 0.536 | 0.1353 | 0.0145 |
| LightGBM (24 features) | **0.790** | **0.579** | **0.447** | **0.576** | **0.1319** | **0.0135** |

Validation AUCs were 0.760 (scorecard) and 0.779 (LightGBM); test is slightly higher for both, which is within sampling noise (test AUC 95% CI: LightGBM 0.776–0.803, scorecard 0.756–0.786). For context, a model that always predicts the base rate has a Brier score of about 0.172.

| Decision rule (test set, NT$) | PD cutoff | Approval rate | Bad rate in approved | Profit | vs. approve all |
|---|---:|---:|---:|---:|---:|
| Approve everyone | n/a | 100% | 22.1% | −37.7M | n/a |
| Scorecard, cutoff from validation | 11.0% | 33.8% | 8.1% | 12.4M | +50.1M |
| **LightGBM, cutoff from validation** | **11.5%** | **33.1%** | **7.0%** | **14.8M** | **+52.5M** |
| LightGBM at analytic break-even PD | 11.8% | 34.2% | 7.0% | 15.2M | +52.9M |

**Confusion matrix at the 11.5% cutoff:** 1,850 good accounts approved, 2,823 good accounts declined, 139 defaulters approved, 1,188 defaulters declined. That catches **89.5%** of defaults; 29.6% of declines are actual defaulters. For contrast, a naive 50% cutoff approves 88.7% of accounts but catches only 35.6% of defaults. The business threshold is far below 50% because a missed default costs 7.5× what a good account earns.

![ROC and KS](figures/03_roc_ks.png)

| Assumption sensitivity (LightGBM) | Margin 5% | Margin 10% | Margin 15% |
|---|---|---|---|
| **LGD 45%** | cutoff 11.5%, approve 33%, NT$6.0M | cutoff 16.5%, approve 54%, NT$24.5M | cutoff 25.0%, approve 73%, NT$47.7M |
| **LGD 75%** | cutoff 7.0%, approve 13%, NT$1.9M | **cutoff 11.5%, approve 33%, NT$14.8M** | cutoff 16.5%, approve 54%, NT$34.2M |
| **LGD 90%** | cutoff 7.0%, approve 13%, NT$1.0M | cutoff 11.5%, approve 33%, NT$12.1M | cutoff 13.5%, approve 42%, NT$29.5M |

The approval rate swings from 13% to 73% across reasonable assumptions, so **the cutoff is an economics decision, not a modelling one**. The model supplies a calibrated PD; LGD and margin set the price of being wrong.

| Top SHAP drivers (LightGBM, test) | Share of mean \|SHAP\| |
|---|---:|
| Worst delinquency, last 3 months | 20.3% |
| Worst delinquency, last 6 months | 15.4% |
| September repayment status | 10.2% |
| Average payment amount, 6 months | 8.2% |
| September statement balance | 5.7% |
| Months with zero payment | 4.9% |

<p float="left"><img src="figures/08_shap_beeswarm.png" width="49%"/> <img src="figures/04_calibration.png" width="40%"/></p>

### Fairness audit (attributes never shown to the model)
At the 11.5% cutoff, adverse impact ratios (group approval rate ÷ highest group's rate) fall below the 0.8 "four-fifths" screen for ages **21–29 (0.76)** and **50+ (0.74)**, and for **university (0.77)** and **high-school (0.66)** education. Lower approval rates mostly line up with higher observed default rates (e.g. high school 26.5% vs graduate school 19.2%), and ranking quality is similar across sex and age (within-group AUC 0.76–0.80). Excluding protected attributes does **not** guarantee fair outcomes, because behaviour and credit-line size can act as proxies. A real lender would need a compliance-led disparate-impact review and a search for less discriminatory alternatives. Groups with fewer than 100 test accounts (education "other", marital "other") are too small to interpret. See `results/fairness_audit.csv` and `figures/09_fairness.png`.

## Limitations
- **Old, unusual data.** Taiwan in 2005 was in the middle of a credit card debt crisis; a 22% one-month default rate is far above any normal card book. Results don't transfer to a modern US portfolio.
- **Behavioural, not application, scoring.** The strongest predictors are current delinquency. This model scores existing accounts (e.g. line renewal or line cuts); a new-applicant model would lack this history and perform worse.
- **Stylised economics.** LGD, CCF and margin are stated assumptions, not estimates from recovery data, and a 10% margin is generous for a one-month horizon. Treat NT$ figures as illustrative; the sensitivity grid shows how much they move.
- **No out-of-time test.** The data covers a single outcome month, so the split is random rather than by time. Production credit models are validated on a later period to capture drift.
- **Validation reuse.** Validation picks the early-stopping point, the grid winner and the cutoff, so validation metrics are slightly optimistic. Test was used once.
- **Fairness proxies.** See above; the four-fifths ratio is a screening heuristic, not a legal test.

## Reproduce
Python **3.13** was used.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_data.py   # ~5 MB from UCI, checksum-verified
.venv/bin/python main.py                    # ~20 s on 8 cores; writes results/, figures/, reports/REPORT.md
.venv/bin/python -m pytest -q               # 9 tests
```
Or `make setup && make reproduce`. Runs are deterministic (fixed seeds); rerunning reproduces every number above.

## Project layout
```
scripts/download_data.py     fetch UCI file, verify SHA-256 (raw data is git-ignored)
main.py                      end-to-end pipeline
src/credit_risk/
  data.py                    load, clean undocumented codes, stratified 60/20/20 split
  features.py                24 row-level behavioural features (no target, no demographics)
  woe.py                     WoE binning (monotone merge, min bin size) and IV
  scorecard.py               IV/correlation/sign selection, logistic fit, points scaling
  gbm.py                     LightGBM grid with early stopping; 5-fold CV stability check
  metrics.py                 AUC, Gini, KS, Brier, ECE, calibration table, bootstrap CIs, confusion
  business.py                EAD, expected loss, profit curve, cutoff selection, profit bootstrap
  explain.py                 SHAP values, importance, per-customer reason codes
  fairness.py                group approval/default rates, adverse impact ratio, group AUC
  plots.py, report.py        charts and auto-generated reports/REPORT.md
notebooks/01_eda.ipynb       exploratory analysis (executed)
results/                     every number in this README (CSV/JSON)
figures/                     9 charts
tests/                       unit tests on synthetic fixtures + real-data integrity checks
```

## Data source and license
Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not redistributed here; downloaded at runtime.

Independent educational project; not a production credit model or lending advice.
