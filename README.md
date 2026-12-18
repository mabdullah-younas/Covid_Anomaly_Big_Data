# Anomaly Detection in US Hospital Demand and Capacity (2020–2024)

**Big Data Analytics (BDA) Semester Project — BS Data Science (Fall 2026)**  
**Problem Statement:** Problem 6 — Anomaly Detection in Historical U.S. Hospital Reports

An end-to-end, reproducible Big Data Analytics pipeline that ingests, cleans, engineers leak-free temporal features, detects anomalies using both robust statistical baselines and unsupervised machine learning (**Isolation Forest** & **LOF**), validates findings via controlled synthetic shock injection, and presents interactive results in a **Streamlit dashboard**.

---

## Key Research Questions
1. **RQ1:** Which hospital-week records demonstrate unusually high patient admissions, bed occupancy, or ICU utilization?
2. **RQ2:** Are unusual observations isolated incidents or concentrated in particular geographical regions and reporting periods?
3. **RQ3:** How can genuine hospital demand surges be distinguished from reporting errors, incomplete records, and inconsistent measurements?
4. **RQ4:** Which recurring anomalies deserve further investigation by healthcare authorities?

---

## Key Verified Findings
- **Data Engineering:** Compressed the 630.31 MB raw HHS CSV (`1,698,334 × 94`) to a **76.29 MB** Zstandard Parquet Bronze layer (**87.9% reduction**). Identified and resolved an overlapping Friday-vs.-Sunday reporting series quirk, producing a clean **923,894-row Silver panel** (`5,155` unique hospitals, `56` states/territories, `186` consecutive Sunday-anchored weeks from `2020-08-02` to `2024-02-18`).
- **Evidence-Based Classification (RQ3):**
  - **24,174 Category 1 Operational Anomalies (2.62%)** — multi-method consensus surges (median inpatient occupancy `83.08%`, median ICU occupancy `89.69%`, median `52` weekly confirmed COVID-19 adult admissions).
  - **2,214 Category 2 Reporting / Data-Quality Anomalies (0.24%)** — logical inconsistencies (`COVID census > occupied beds`), negative count errors, or severe partial-week coverage (`< 5` days).
  - **46,433 Category 3 Requires Further Investigation (5.03%)** — single-method or limited-history signals.
- **Hybrid Validation:** Controlled synthetic injection on `20,000` clean hospital-weeks showed the hybrid ensemble (`Temporal Robust Z OR Isolation Forest`) achieves **93.36%–99.52%** sensitivity on severe/extreme admission surges and **88.74%–97.83%** sensitivity on severe/extreme occupancy and available-bed drops.

---

## Repository Structure

```text
BDA_Covid_Project/
├── config.py                         # Centralized relative paths, schema & model parameters
├── requirements.txt                  # Pinned Python dependencies
├── PROJECT_NOTES.md                  # Plain-language study & viva reference guide
├── PROGRESS_LOG.md                   # Phase-by-phase execution & audit log
├── data/
│   ├── data_dictionary.md            # Verified 94-column schema & HHS conventions
│   ├── raw/                          # Place original HHS CSV here (excluded from Git)
│   └── processed/                    # Bronze, Silver & Gold Parquet files (excluded from Git)
├── notebooks/
│   ├── 01_data_understanding.ipynb   # Raw inspection & Bronze Parquet ingestion
│   ├── 02_data_preprocessing.ipynb   # Silver cleaning, Sunday panel & quality audit
│   ├── 03_exploratory_analysis.ipynb # Temporal, state-normalized & facility EDA
│   ├── 04_feature_engineering.ipynb  # Leak-free Gold features + anti-leakage unit test
│   ├── 05_statistical_anomalies.ipynb# Stratified IQR, Robust Z-Score & Temporal Rolling
│   ├── 06_ml_anomaly_detection.ipynb # Isolation Forest (full panel) & LOF (50k sample)
│   ├── 07_results_and_validation.ipynb # Classification, persistence, synthetic validation
│   └── 08_advanced_anomaly_insights.ipynb # Staffing contractions, ED lead-lag, flu co-surges & county saturation
├── outputs/
│   ├── figures/                      # 20 publication-ready high-res PNG figures
│   ├── tables/                       # Summary CSVs, audits, ranked hospitals & advanced insight tables
│   └── anomaly_results/              # Precomputed Parquet results & model comparison CSV
├── dashboard/
│   └── app.py                        # Interactive 7-section Streamlit dashboard
└── report/
    └── final_report.md               # Complete academic research report
```

---

## Setup & Reproduction Instructions

### 1. Clone & Create Virtual Environment
```powershell
git clone <your-repo-url>
cd BDA_Covid_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Obtain the Raw Dataset
Because the raw HHS CSV (`630.31 MB`) exceeds GitHub's 100 MB file limit, it is excluded via `.gitignore`. Download *COVID-19 Reported Patient Impact and Hospital Capacity by Facility* from [HealthData.gov](https://healthdata.gov/) and place it at:
```text
data/raw/covid_hospital_capacity_raw.csv
```

### 3. Execute Notebooks in Order
Run notebooks `01` through `07` sequentially (via Jupyter Lab/Notebook or `nbconvert`):
```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_exploratory_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_statistical_anomalies.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/06_ml_anomaly_detection.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/07_results_and_validation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/08_advanced_anomaly_insights.ipynb
```

### 4. Launch the Interactive Dashboard
```powershell
streamlit run dashboard/app.py
```

---

## Dataset Source & Disclaimer
Data originates from the U.S. Department of Health and Human Services (HHS) / CDC NHSN public hospital capacity dataset. Statistical and machine learning anomalies highlight unusual operational or reporting patterns and **do not** constitute confirmed clinical failures or hospital emergencies without domain verification.
