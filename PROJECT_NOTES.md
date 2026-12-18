# Project Study Notes & Methodological Decisions

**Project Title:** Anomaly Detection in US Hospital Demand and Capacity: A Historical Analysis of COVID-19 Hospital Reports (2020–2024)  
**Course:** Big Data Analytics (BDA) — BS Data Science (Fall 2026)  
**Problem Focus:** Problem 6 — Anomaly Detection

This document is a plain-language reference explaining *what* we did, *why* we made each technical and analytical decision, and *how* to defend these choices during project evaluation or viva.

---

## 1. Research Questions

1. **RQ1:** Which hospital-week records demonstrate unusually high patient admissions, bed occupancy, or ICU utilization?
2. **RQ2:** Are unusual observations isolated incidents or concentrated in particular geographical regions and reporting periods?
3. **RQ3:** How can genuine hospital demand surges be distinguished from reporting errors, incomplete records, and inconsistent measurements?
4. **RQ4:** Which recurring anomalies deserve further investigation by healthcare authorities?

---

## 2. Data Engineering Architecture (Medallion Workflow)

To follow industry-standard Big Data Analytics practices, the project separates data into four immutable/traceable layers:

| Layer | File Location | Purpose | Transformations Applied |
| :--- | :--- | :--- | :--- |
| **Raw** | `data/raw/covid_hospital_capacity_raw.csv` | Original HHS CSV (630.31 MB, 1,698,334 × 94). Never modified. | None. |
| **Bronze** | `data/processed/hospital_data_bronze.parquet` | Validated, schema-enforced Parquet copy of raw data. | Exact 1,698,334 rows preserved; string types enforced for IDs (`hospital_pk`, `ccn`, `zip`, `fips_code`) so leading zeros are preserved; dates parsed; Zstandard compression. No rows dropped, no sentinels altered. |
| **Silver** | `data/processed/hospital_data_clean.parquet` | Cleaned analytical panel ready for EDA & feature engineering. | Filtered to the consistent Sunday-anchored weekly series (923,894 rows, 186 weeks); `-999999` privacy sentinels converted to `NaN` with explicit suppression flags; non-sentinel negative errors flagged; completeness & reporting-quality indicators added. |
| **Gold** | `data/processed/hospital_features.parquet` | Engineered feature table for statistical & ML anomaly detection. | Utilization ratios, available beds, strictly past-only rolling medians/MADs (4/8/12 weeks), lag deltas, hospital size tiers, and reporting-quality features. Zero future data leakage. |

### Why Parquet + Polars + Pandas?
* **Parquet (with Zstandard compression):** Columnar binary format that shrinks the 630 MB CSV down to ~80–110 MB, stores exact data types (no repeated type inference or leading-zero corruption), and allows reading only the columns needed for a given notebook in under 1 second (vs. ~31 seconds and >2.1 GB RAM in Pandas for the raw CSV).
* **Polars:** Used for multi-threaded CSV ingestion, Parquet writing, large group-by aggregations, and per-hospital temporal rolling windows.
* **Pandas:** Used for Scikit-learn interfaces, SciPy statistics, Matplotlib/Seaborn/Plotly visualizations, and Streamlit display tables.

---

## 3. Key Data Discovery & Decisions (Important for Viva!)

### Decision 1: Resolving the Overlapping Friday vs. Sunday Reporting Series
* **What we discovered:** The raw CSV contains **1,698,334 rows** and **336 unique `collection_week` dates** spanning `2020-07-31` to `2024-02-18`, even though a 3.5-year period only has ~186 weeks.
* **Why it happened:** HHS originally anchored weekly reports on **Fridays** (`2020-07-31` to `2023-06-09`, `774,440` rows, mainly `publication_date = 2023-06-23`). When CDC/NHSN transitioned reporting in 2023–2024, they switched the week boundary to **Sundays** and backfilled the entire history (`2020-08-02` to `2024-02-18`, `923,894` rows, mainly `publication_date = 2024-03-08`). Both series were stacked in the downloaded CSV.
* **Why we could NOT ignore this:** Leaving both series in the analytical table would place the same hospital in the dataset **twice per calendar week (2 days apart)** from 2020 to mid-2023—corrupting lag-1 deltas, 4/8/12-week rolling windows, and double-counting national/state admissions before June 2023.
* **Our decision:** Preserve **all 1,698,334 rows in Bronze** for full auditability, and filter to the **consistent Sunday-anchored series (923,894 rows, 186 consecutive weeks, 5,155 unique hospitals)** in Silver. We explicitly document the excluded Friday legacy series in the cleaning audit.

### Decision 2: Distinguishing Privacy Suppression (`-999999`) from Missing Values and Errors
* **What we discovered:** **63 of 94 columns** contain `-999999` (or `-999999.0`), which is the official HHS privacy redaction sentinel for non-zero counts `< 4` (i.e., 1, 2, or 3 patients).
* **Why we NEVER replace `-999999` or `NaN` with `0`:** A suppressed value means *1–3 patients*, not zero; a missing value means *not reported*, not zero. Replacing them with zero would create artificial spikes whenever a hospital crosses from 3 patients (suppressed) to 4 patients (reported).
* **Our decision:** Replace `-999999` with `NaN` in Silver numeric columns while storing explicit `*_is_suppressed` indicators and per-row suppression counts. Separately, flag the **8 non-sentinel negative values** (e.g., `-18.0`, `-1.0`, `-0.1`) as `has_negative_value_error` (Category 2: reporting/data-quality anomalies).

### Decision 3: Preserving Leading Zeros in Facility & Geographic Identifiers
* `hospital_pk` (255,127 leading zeros; includes 64-char hashed IDs), `ccn` (255,125), `zip` (105,671), and `fips_code` (249,457) are explicitly cast to `String` on ingestion so identifiers are never corrupted into integers or floats.

---

## 4. Phase-by-Phase Summary & Viva Talking Points

- **Notebook 01 (Bronze):** Raw CSV (630.31 MB) → Bronze Parquet (76.29 MB, **87.9% size reduction**), preserving all 1,698,334 × 94 cells verbatim.
- **Notebook 02 (Silver):** Filtered to consistent Sunday-anchored series (**923,894 rows**, 186 consecutive weeks, 5,155 hospitals). `84.10%` of rows had ≥1 `-999999` privacy sentinel; `4.45%` had partial-week reporting (<7 days); `732` rows had strict logical reporting inconsistencies.
- **Notebook 03 (EDA):** Median inpatient occupancy **67.97%**, median adult ICU occupancy **78.57%**, COVID-19 adult admissions heavily right-skewed (`skewness = 8.20`) — proving why Median/MAD/IQR and facility stratification are required.
- **Notebook 04 (Gold):** All rolling medians (4/8/12w), rolling MADs, and high-pressure streaks are shifted by 1 week (`shift(1)`) per hospital before rolling. Verified zero future leakage via an automated perturbation unit test.
- **Notebook 05 (Statistical):** Stratified IQR (`3.88%`), Hospital Robust Z > 3.5 (`3.07%`), Past-Only Temporal 8w (`3.28%`); `2.26%` (`20,855` rows) reached ≥2-method statistical consensus.
- **Notebook 06 (ML):** Isolation Forest scored `803,777` eligible hospital-weeks in **29.31s** (166.8 MB peak RAM) on 10 non-redundant operational/temporal features; LOF benchmarked on a 50,001-row stratified sample (`0.066` Jaccard with IF because LOF flags local density pockets vs. global surges).
- **Notebook 07 (Validation & Classification):**
  - **24,174 Category 1 Operational Anomalies (2.62%)** — clean multi-method consensus surges (median inpatient occ `83.08%`, ICU occ `89.69%`, `52` weekly COVID admissions).
  - **2,214 Category 2 Reporting / Data-Quality Anomalies (0.24%)** — logical errors or `<5` day coverage.
  - **46,433 Category 3 Requires Further Investigation (5.03%)** — single-method or limited-history signals.
  - **Synthetic Validation Insight (great viva point!):** On single-dimension occupancy/bed-drop shocks, Isolation Forest alone has low recall (`15.6%–40.3%` on occupancy spikes) because 1 shifted feature is diluted in 10D space, whereas our **Hybrid (Temporal Robust Z OR Isolation Forest)** achieves **88.74%–99.52%** recall on severe/extreme shocks!
- **Notebook 08 (Advanced Anomaly Insights):**
  - *Demand vs. Staffing Contraction:* `13.66%` (`1,883` weeks) of high-occupancy (`>=80%`) Category 1 anomalies involved sharp staffed-bed contractions (`9.97%` pure supply contraction with `-27.54%` median staffed-bed drop + `3.69%` compound).
  - *ED Early-Warning Lead-Lag:* Across `75,680` facility ED spike events, Category 1 operational anomaly risk jumps **4.85×** same week (`12.72%`), **5.47×** at `t+1` (`14.33%`), and **5.56×** at `t+2` (`14.57%`) vs. `2.62%` baseline.
  - *COVID + Influenza Compound Surges:* Compound surge weeks (`10,444` hospital-weeks, `1,081` hospitals) reach the highest median inpatient (`87.00%`) and adult ICU (`85.27%`) occupancy of any respiratory regime.
  - *County Simultaneous Saturation:* `342` unique counties experienced multi-hospital simultaneous Category 1 saturation (`>=2` hospitals and `>=50%` of the county simultaneously surging).
- **Dashboard (`dashboard/app.py`):** Run `.\.venv\Scripts\streamlit.exe run dashboard/app.py` from the project root. Now includes 7 sections (A–G) reading precomputed Parquet/CSV files via `@st.cache_data`.
- **GitHub Readiness:** `.gitignore` automatically excludes `.venv/`, `data/raw/*.csv`, `data/processed/*.parquet`, and `outputs/anomaly_results/*.parquet` so `git init && git add . && git commit` stays lightweight and well under GitHub's 100 MB file limit.
