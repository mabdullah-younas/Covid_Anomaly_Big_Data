# Anomaly Detection in U.S. Hospital Demand and Capacity (2020–2024)

An end-to-end, reproducible Big Data Analytics pipeline that ingests **1.70 million facility-week records** from the U.S. HHS/CDC NHSN hospital capacity dataset, compresses them into a **Polars/Parquet Medallion architecture**, engineers strictly past-only temporal features, combines **robust statistical detectors** with **unsupervised machine learning (`IsolationForest` & `LocalOutlierFactor`)**, validates sensitivity via **controlled synthetic shock injection**, and serves results in an interactive **6-section Streamlit dashboard**.

---

## Problem Statement & Research Questions

Hospital capacity surveillance data is noisy, skewed, and subject to privacy suppression (`-999999` sentinels) and reporting-schedule shifts. Naive global thresholds conflate genuine operational surges with data-entry errors or facility-size differences. This project addresses four research questions:

1. **RQ1 (Surge Identification):** Which hospital-week records exhibit unusually high COVID-19 admissions, inpatient bed occupancy, or ICU utilization relative to peer and historical baselines?
2. **RQ2 (Spatiotemporal Concentration):** Are operational anomalies isolated facility incidents, or do they cluster geographically across states and temporally across major pandemic waves?
3. **RQ3 (Signal vs. Noise Separation):** How can genuine hospital demand surges be systematically separated from reporting errors, logical inconsistencies, and partial-week coverage artifacts?
4. **RQ4 (Persistence & Prioritization):** Which facilities experience sustained multi-week stress streaks warranting deeper operational review?

---

## System Architecture

```mermaid
flowchart TD
    A["Raw HHS/CDC CSV<br/>630.31 MB · 1,698,334 × 94"] --> B["Bronze Layer (NB 01)<br/>Zstd Parquet · 76.29 MB (87.9% compression)<br/>Preserves leading-zero IDs (hospital_pk, ccn, zip, fips)"]
    B --> C["Silver Layer (NB 02)<br/>Sunday-Anchored Panel: 923,894 rows · 5,155 hospitals · 186 weeks<br/>Replaces -999999 sentinels & negative errors with null + explicit DQ flags"]
    C --> D["Gold Layer (NB 04)<br/>Capacity ratios, size tiers & strictly past-only shift(1) rolling stats<br/>Verified by automated perturbation anti-leakage assertion"]
    D --> E1["Statistical Detectors (NB 05)<br/>1. Stratified IQR (subtype × size)<br/>2. Hospital Robust Z (1.4826 × MAD)<br/>3. Past-Only 8w Rolling Robust Z"]
    D --> E2["Unsupervised ML (NB 06)<br/>1. Isolation Forest (803,777 rows, 29.3s)<br/>2. Local Outlier Factor (50,001-row benchmark)"]
    E1 --> F["3-Category Evidence Classifier (NB 07)<br/>Cat 1: Operational · Cat 2: Reporting/DQ · Cat 3: Investigate"]
    E2 --> F
    F --> G1["Synthetic Shock Validation (NB 07)<br/>20,000 clean rows × 9 shock scenarios"]
    F --> G2["Interactive Streamlit Dashboard<br/>dashboard/app.py (6 Analytical Views)"]
```

---

## Data Engineering & Quality Discoveries

Before any anomaly detection is run, Notebooks `01`–`02` resolve three structural pitfalls in the raw HHS release:

| Stage | Records | Columns | Size / Compression | Key Engineering Controls |
|---|---:|---:|---|---|
| **Raw CSV** | 1,698,334 | 94 | 630.31 MB | Mixed Friday (774,440) & Sunday (923,894) reporting series |
| **Bronze Parquet** | 1,698,334 | 94 | **76.29 MB (-87.9%)** | Zstandard compression; string-typed IDs prevent leading-zero loss |
| **Silver Panel** | **923,894** | Cleaned | 186 consecutive weeks | Sunday-anchored (`2020-08-02` to `2024-02-18`), `5,155` unique hospitals across `56` states/territories |
| **Gold Features** | 923,894 | Engineered | 803,777 ML-eligible | Strictly past-only `shift(1)` 4/8/12-week rolling medians & MADs |

- **Friday vs. Sunday Series Overlap:** Early HHS releases switched reporting anchors, creating overlapping Friday and Sunday rows. Filtering to the consistent Sunday-anchored series eliminates double-counting across 186 consecutive weeks.
- **Privacy Sentinel Handling (`-999999`):** HHS suppresses small patient counts (`1–3`) with `-999999`. Replacing sentinels with `null` (rather than `0`, which biases distributions downward) while attaching explicit suppression/quality flags preserves statistical integrity.

![Friday vs Sunday Reporting Series Overlap](outputs/figures/fig02_friday_vs_sunday_series_overlap.png)

![Missing Values and Privacy Sentinel Rates](outputs/figures/fig01_missing_and_sentinel_rates.png)

---

## Mathematical & Algorithmic Foundations

1. **Stratified Interquartile Range (Peer Baseline):** Within each `hospital_subtype × hospital_size_tier` stratum, flags extreme upper-tail demand exceeding $Q_3 + 1.5 \times \text{IQR}$ so small rural hospitals are not masked by large urban medical centers.
2. **Hospital-Specific Robust Z-Score (Retrospective Facility Audit):** Uses the Gaussian-consistency MAD estimator to resist outlier masking:
   $$Z_{\text{robust}} = \frac{x - \text{median}(x)}{1.4826 \cdot \text{MAD}(x)}$$
   Applied directionally (`Z > 3.5` for admissions/occupancy; `Z < -3.5` for available beds) with `MAD > 0`, `n_valid >= 12` weeks history, and domain-grounded minimum absolute floors ($\ge 10$ admissions, $\ge 85\%$ occupancy, $\le -15$ available beds) to suppress trivial low-variance alerts.
3. **Past-Only Temporal Rolling Robust Z-Score (Causal Surge Detector):** Computes rolling medians and MADs strictly over prior weeks (`shift(1)` in Polars), verified by an automated future-perturbation invariance test (`04_feature_engineering.ipynb` Cell 7) confirming future shocks never alter past feature values.
4. **Multivariate Unsupervised ML (`IsolationForest` & `LOF`):** Fits `IsolationForest(n_estimators=150, max_samples=256)` across all `803,777` eligible hospital-weeks (`29.31s`, `166.8 MB` peak traced RAM) on 10 operational/temporal features (with a 6-feature core ablation and `1% / 2% / 5%` contamination sweep), benchmarked against `LocalOutlierFactor` on a `50,001`-row stratified sample.

---

## Verified Empirical Results

### 1. Statistical & ML Detector Comparison

| Detector | Scope | Flagged Hospital-Weeks | Panel Share | Unique Hospitals |
|---|---|---:|---:|---:|
| Stratified IQR ($1.5\times$, subtype × size) | Full Silver panel | 35,885 | 3.884% | 3,141 |
| Hospital Robust Z-Score ($Z > 3.5$ directional + floors) | Full Silver panel | 28,383 | 3.072% | 2,645 |
| Past-Only Temporal Rolling (8-week, $Z > 3.5$) | Full Silver panel | 30,336 | 3.283% | 4,211 |
| **Consensus Statistical ($\ge 2$ methods)** | Full Silver panel | **20,855** | **2.257%** | **2,713** |
| **Unanimous Statistical (All 3 methods)** | Full Silver panel | **5,052** | **0.547%** | **1,543** |
| Isolation Forest (2% contamination, 50k benchmark) | 50,001 sample | 986 | 1.972% | — |
| Local Outlier Factor (2%, 50k benchmark) | 50,001 sample | 1,000 | 2.000% | Jaccard w/ IF: `0.066` |

![Statistical Anomalies Over Time](outputs/figures/fig10_statistical_anomalies_over_time.png)

![Admissions vs Occupancy Multivariate Anomalies](outputs/figures/fig12_admissions_vs_occupancy_anomalies.png)

### 2. Evidence-Based 3-Category Classification (RQ3)

To separate genuine surges from reporting errors and single-model noise, all `923,894` hospital-weeks are classified into four mutually exclusive categories:

| Category | Hospital-Weeks | Panel % | Unique Hospitals | Median Inpatient Occ. | Median ICU Occ. | Median Weekly COVID Adm. | Median Max Robust Z |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal** | 851,073 | 92.12% | 5,155 | 66.67% | 77.25% | 0.0 | 0.16 |
| **Category 1: Operational Anomaly** | **24,174** | **2.62%** | **3,064** | **83.08%** | **89.69%** | **52.0** | **4.55** |
| **Category 2: Reporting / Data-Quality Anomaly** | **2,214** | **0.24%** | **611** | 94.81% | 92.53% | 12.0 | 1.96 |
| **Category 3: Requires Further Investigation** | **46,433** | **5.03%** | **4,492** | 77.40% | 83.74% | 18.0 | 1.79 |

![Model Agreement and Evidence Categories](outputs/figures/fig13_model_agreement_and_categories.png)

### 3. Spatiotemporal Concentration & Facility Persistence (RQ2 & RQ4)

Operational anomalies concentrate sharply during major national waves (Winter 2020–21, Delta Fall 2021, Omicron Winter 2021–22) and exhibit distinct state-normalized intensity patterns and recurring multi-week hospital pressure streaks:

![State Anomaly Rates and Temporal Heatmap](outputs/figures/fig14_state_anomaly_rates_and_heatmap.png)

![Hospital Persistence and Timeline](outputs/figures/fig15_hospital_persistence_and_timeline.png)

---

## Controlled Synthetic Shock Validation

Because historical hospital capacity reports lack ground-truth anomaly labels, we evaluate detector sensitivity by injecting 9 controlled shock scenarios into `20,000` clean hospital-weeks (`07_results_and_validation.ipynb`):

| Injected Shock Scenario | Magnitude | Temporal Robust Z Recall | Isolation Forest Recall | Hybrid (`Temporal Z OR IF`) Recall |
|---|---|---:|---:|---:|
| COVID Admissions Surge | Moderate (`+25`) | 61.66% | 14.23% | **65.23%** |
| COVID Admissions Surge | Severe (`+60`) | 85.65% | 76.50% | **93.36%** |
| COVID Admissions Surge | Extreme (`+120`) | 94.64% | 97.52% | **99.52%** |
| Inpatient Occupancy Spike | Moderate (`+18 pp`) | 60.37% | 2.76% | **61.60%** |
| Inpatient Occupancy Spike | Severe (`+30 pp`) | 86.51% | 15.63% | **88.74%** |
| Inpatient Occupancy Spike | Extreme (`+45 pp`) | 94.56% | 40.31% | **96.45%** |
| Available Beds Drop | Moderate (`-30 beds`) | 60.28% | 0.65% | **60.52%** |
| Available Beds Drop | Severe (`-70 beds`) | 89.28% | 2.54% | **89.58%** |
| Available Beds Drop | Extreme (`-140 beds`) | 97.71% | 4.23% | **97.83%** |

**Key Methodological Finding:** `IsolationForest` excels at extreme multivariate admission surges (`97.52%`) but misses univariate 1D capacity shocks (`0.65%–4.23%` on available-bed drops) because tree splits distribute across all 10 features. Pairing past-only `Temporal Robust Z` with `IsolationForest` produces a complementary hybrid detector achieving **88.74%–99.52%** sensitivity on severe and extreme shocks.

![Synthetic Shock Validation and Sensitivity Analysis](outputs/figures/fig16_synthetic_validation_sensitivity.png)

---

## Repository Structure

```text
Covid_Anomaly_Big_Data/
├── config.py                            # Centralized relative paths, schema & model parameters
├── requirements.txt                     # Pinned Python dependencies
├── PROJECT_NOTES.md                     # Study & methodology reference notes
├── PROGRESS_LOG.md                      # Phase-by-phase execution log
├── data/
│   ├── data_dictionary.md               # Verified 94-column schema & HHS conventions
│   ├── raw/                             # Place raw HHS CSV here (excluded from Git)
│   └── processed/                       # Bronze, Silver & Gold Parquet layers (excluded from Git)
├── notebooks/
│   ├── 01_data_understanding.ipynb      # Raw inspection & Bronze Parquet compression
│   ├── 02_data_preprocessing.ipynb      # Sunday panel filtering, sentinel cleaning & DQ audit
│   ├── 03_exploratory_analysis.ipynb    # Temporal, state-normalized & facility EDA
│   ├── 04_feature_engineering.ipynb     # Past-only Gold features + anti-leakage perturbation test
│   ├── 05_statistical_anomalies.ipynb   # Stratified IQR, Robust Z-Score & Temporal Rolling Z
│   ├── 06_ml_anomaly_detection.ipynb    # Isolation Forest (803k rows) & LOF (50k sample)
│   └── 07_results_and_validation.ipynb  # 3-category classification, persistence & synthetic shocks
├── outputs/
│   ├── figures/                         # 16 high-resolution PNG figures
│   ├── tables/                          # 18 summary, audit & ranked-facility CSV tables
│   └── anomaly_results/                 # Model comparison CSV + precomputed Parquet outputs
├── dashboard/
│   └── app.py                           # Interactive 6-section Streamlit + Plotly dashboard
└── report/
    └── final_report.md                  # Full written technical report
```

---

## Setup & Reproduction

### 1. Clone & Create Environment
```powershell
git clone https://github.com/mabdullah-younas/Covid_Anomaly_Big_Data.git
cd Covid_Anomaly_Big_Data
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Obtain the Raw HHS/CDC Dataset
Because the raw CSV (`630.31 MB`) exceeds GitHub's 100 MB limit, it is excluded via `.gitignore`. Download *COVID-19 Reported Patient Impact and Hospital Capacity by Facility* (HealthData.gov / HHS NHSN public release) and place it at:
```text
data/raw/covid_hospital_capacity_raw.csv
```

### 3. Execute Pipeline Notebooks Sequentially
```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_exploratory_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_statistical_anomalies.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/06_ml_anomaly_detection.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/07_results_and_validation.ipynb
```

### 4. Launch Interactive Dashboard
```powershell
streamlit run dashboard/app.py
```

---

## Limitations & Scientific Disclosure

- **Signal Types Are Distinct:** This pipeline explicitly separates **observed operational anomalies** (Category 1), **reporting/data-quality errors** (Category 2), **single-method investigation flags** (Category 3), and **synthetic injection recall**. Synthetic shock recall measures sensitivity under controlled perturbations and must **not** be interpreted as real-world ground-truth predictive accuracy.
- **Retrospective vs. Causal Baselines:** The *Past-Only Temporal Rolling Z-Score* (`shift(1)`) is strictly causal, whereas the *Hospital-Specific Robust Z-Score* uses each facility's full 3.5-year median/MAD for historical retrospective auditing.
- **Structural ICU Missingness:** Roughly half of facility-weeks lack adult ICU beds; `SimpleImputer(strategy="median")` is used prior to `IsolationForest`, which should be considered when interpreting ICU-driven multivariate scores.
- **Non-Clinical Disclaimer:** Public U.S. HHS/CDC facility-level data contains no patient PII. Flagged hospital-weeks represent statistical or ML deviations and do **not** constitute confirmed clinical failures or hospital emergencies without operational verification.
