# Anomaly Detection in US Hospital Demand and Capacity: A Historical Analysis of COVID-19 Hospital Reports (2020–2024)

**Course:** Big Data Analytics (BDA) — BS Data Science  
**Semester:** Fall 2026  
**Problem Focus:** Problem 6 — Anomaly Detection  

---

## 1. Abstract

This study develops an end-to-end, reproducible Big Data Analytics pipeline to detect and classify unusual hospital demand and capacity events in U.S. Department of Health and Human Services (HHS) facility-level COVID-19 hospital reports (2020–2024). Inspecting the raw 630.31 MB source file (`1,698,334` rows × `94` columns) uncovered a major structural quirk: two overlapping weekly reporting series (a legacy Friday-anchored series through June 2023 and a backfilled Sunday-anchored series through February 2024) stacked in the same dataset. Using a Medallion data engineering architecture (Raw → Bronze → Silver → Gold) implemented with Polars and Zstandard-compressed Parquet (achieving an **87.9% storage reduction** to 76.29 MB in Bronze), we standardized on the consistent **Sunday-anchored panel of 923,894 hospital-weeks across 5,155 unique facilities and 56 states/territories (186 consecutive weeks, `2020-08-02` to `2024-02-18`)**.

We engineered strictly past-only temporal rolling baselines (4-, 8-, and 12-week medians and rolling MADs, verified leak-free via unit testing) and evaluated a hybrid detection framework combining **Stratified Interquartile Range (IQR)**, **Hospital-Specific Robust Z-Score (`|Z| > 3.5`)**, **Past-Only Temporal Rolling Detection**, **Isolation Forest** (`803,777` eligible hospital-weeks scored in 29.31 seconds), and **Local Outlier Factor (LOF)** on a 50,001-row stratified sample. Using a transparent three-category evidence framework, we separated **24,174 high-confidence Operational Anomalies (2.62% of the panel, median inpatient occupancy 83.08%, median ICU occupancy 89.69%, median 52 weekly confirmed COVID-19 admissions)** from **2,214 Reporting/Data-Quality Anomalies (0.24%)** and **46,433 single-method records requiring further investigation (5.03%)**. Controlled synthetic shock injection across 20,000 clean hospital-weeks demonstrated that the hybrid ensemble achieves **93.36%–99.52% recall** on severe-to-extreme admission surges and **88.74%–97.83% recall** on severe-to-extreme occupancy and available-bed shocks, substantially outperforming Isolation Forest alone on single-dimension capacity shocks.

---

## 2. Introduction

During the COVID-19 pandemic (2020–2024), U.S. hospitals experienced unprecedented fluctuations in inpatient demand, intensive care unit (ICU) utilization, and staffed bed availability. Detecting unusual hospital-week observations at national scale is critical for public health situational awareness, surge resource allocation, and data-quality auditing. However, operational healthcare reporting data is notoriously noisy: facility sizes span from 10-bed rural Critical Access Hospitals to 1,000+ bed urban medical centers, small counts (`1–3` patients) are privacy-suppressed using sentinel values (`-999999`), reporting coverage varies between 0 and 7 days per week, and reporting definitions evolved over time.

Treating every statistical outlier as an operational crisis leads to high false-alarm rates and misallocated attention. Consequently, this research frames hospital anomaly detection as an **evidence-based analytical problem** that integrates Big Data engineering, facility-stratified robust statistics, strictly past-only temporal modeling, unsupervised machine learning, and transparent classification to distinguish genuine demand surges from reporting artifacts.

---

## 3. Problem Statement

**Selected Problem Statement (Problem 6 — Anomaly Detection):** Identify unusual changes in hospital demand, patient admissions, bed occupancy, and resource availability across U.S. hospital facilities using statistical and machine learning techniques, while systematically distinguishing plausible operational demand surges from reporting errors, incomplete records, and inconsistent measurements.

---

## 4. Research Objectives

1. Design a scalable, reproducible Medallion data engineering workflow (Raw → Bronze → Silver → Gold) using Parquet and Polars/Pandas.
2. Profile dataset schema, missingness, privacy suppression (`-999999`), reporting cadence, and structural inconsistencies prior to modeling.
3. Engineer leak-free operational, utilization, and past-only temporal features tailored to heterogeneous hospital facilities.
4. Implement and compare statistical baselines (Stratified IQR, Hospital Robust Z-Score, Temporal Rolling) against unsupervised machine learning models (Isolation Forest and LOF).
5. Build a transparent evidence-based classification and persistence framework to rank hospitals and regions warranting further investigation.
6. Deliver an interactive Streamlit dashboard and reproducible GitHub repository.

---

## 5. Research Questions

- **RQ1:** Which hospital-week records demonstrate unusually high patient admissions, bed occupancy, or ICU utilization?
- **RQ2:** Are unusual observations isolated incidents or concentrated in particular geographical regions and reporting periods?
- **RQ3:** How can genuine hospital demand surges be distinguished from reporting errors, incomplete records, and inconsistent measurements?
- **RQ4:** Which recurring anomalies deserve further investigation by healthcare authorities?

---

## 6. Dataset Description

- **Source:** U.S. Department of Health and Human Services (HHS) / CDC NHSN, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility* (HealthData.gov).
- **Raw File:** `data/raw/covid_hospital_capacity_raw.csv` (**630.31 MB**, UTF-8 without BOM, LF line endings).
- **Raw Dimensions:** **1,698,334 rows × 94 columns**, covering **5,956** unique `hospital_pk` identifiers, **56** state/territory codes (50 U.S. states + DC, AS, GU, MP, PR, VI), and **336** unique `collection_week` dates (`2020-07-31` to `2024-02-18`).
- **Schema Groups:** 12 identifier/geographic/metadata fields, 19 seven-day sum capacity/census fields, 19 seven-day reporting coverage fields (`0–7` days, 0% nulls), 25 seven-day sum admission/ED visit fields, and 19 seven-day average capacity/census fields.
- **Key Structural Finding:** The raw CSV stacks two overlapping weekly reporting series:
  - **Sunday-anchored series:** **923,894 rows**, **186 consecutive weeks** (`2020-08-02` to `2024-02-18`), **5,155 unique hospitals**, primarily published `2024-03-08` (921,362 rows).
  - **Friday-anchored legacy series:** **774,440 rows**, **150 weeks** (`2020-07-31` to `2023-06-09`), **5,919 unique hospitals**, primarily published `2023-06-23` (745,431 rows).

![Friday vs Sunday Series Overlap](../outputs/figures/fig02_friday_vs_sunday_series_overlap.png)

---

## 7. Data Engineering & Processing Methodology

We implemented a four-layer Medallion architecture:

| Layer | Artifact | Dimensions | File Size | Purpose |
| :--- | :--- | ---: | ---: | :--- |
| **Raw** | `data/raw/covid_hospital_capacity_raw.csv` | 1,698,334 × 94 | 630.31 MB | Immutable original source file. |
| **Bronze** | `data/processed/hospital_data_bronze.parquet` | 1,698,334 × 94 | 76.29 MB | Verbatim Parquet ingestion (87.9% compression via Zstandard); strict string types preserving leading zeros in `hospital_pk` (255,127), `ccn` (255,125), `zip` (105,671), and `fips_code` (249,457). |
| **Silver** | `data/processed/hospital_data_clean.parquet` | 923,894 × 116 | ~37 MB | Standardized Sunday-anchored 186-week panel; `-999999` sentinels and negative errors set to `null` with explicit quality/suppression flags. |
| **Gold** | `data/processed/hospital_features.parquet` | 923,894 × 101 | ~75 MB | Engineered capacity, utilization, and strictly past-only temporal features ready for anomaly detection. |

Using **Polars** reduced full dataset ingestion from **30.77 seconds (2,124 MB RAM)** in Pandas CSV read to **<2 seconds** in Parquet read, while **Pandas + Scikit-learn** provided clean interfaces for statistical summaries, Isolation Forest, LOF, and Streamlit visualization.

---

## 8. Data Cleaning & Quality Audit

All cleaning actions are documented in `outputs/tables/data_cleaning_audit.csv`:

| Audit Item | Record Count | % Reference | Decision & Rationale |
| :--- | ---: | ---: | :--- |
| Bronze original records | 1,698,334 | 100.00% | Preserved verbatim from raw CSV |
| Exact duplicate rows | 0 | 0.00% | None found |
| Legacy Friday-anchored rows excluded | 774,440 | 45.60% | Prevented 2-day overlapping double-counting (2020–2023) |
| **Silver records retained (Sunday panel)** | **923,894** | **54.40%** | **186 consecutive 7-day-spaced weeks, 5,155 hospitals** |
| Rows with ≥1 `-999999` privacy sentinel | 777,015 | 84.10% | Converted to `null` with explicit flags; never imputed to 0 |
| Rows with ≥1 true missing numeric field | 461,498 | 49.95% | Preserved via `n_true_null_cols`; never imputed to 0 |
| Rows with non-sentinel negative error | 1 | 0.0001% | Invalid negative cell set to `null`; row retained & flagged |
| Rows with inpatient occupancy > 100% | 3,912 | 0.42% | Retained & flagged (0 rows > 150%) |
| Rows with adult ICU occupancy > 100% | 2,772 | 0.30% | Retained & flagged (0 rows > 150%) |
| Rows with COVID census > occupied beds | 731 | 0.079% | Retained & flagged as logical reporting inconsistency |
| Rows with partial-week reporting (< 7 days) | 41,068 | 4.45% | Retained & flagged via coverage indicators |
| Rows with any strict reporting inconsistency | 732 | 0.08% | Routed to Category 2 classification in Notebook 07 |

![Missingness vs Privacy Suppression](../outputs/figures/fig01_missing_and_sentinel_rates.png)

---

## 9. Exploratory Data Analysis

Key operational baselines established in Notebook 03 (`outputs/tables/eda_summary_statistics.csv`):

- **Inpatient Occupancy (%):** Mean `65.16%`, Median `67.97%`, IQR `47.78%–84.65%`, p95 `98.25%`, Max `145.0%` (`90.63%` valid).
- **Adult ICU Occupancy (%):** Mean `73.39%`, Median `78.57%`, IQR `60.31%–91.00%`, p95 `100.0%`, Max `150.0%` (`49.03%` valid due to hospitals without adult ICUs or `<4` privacy suppression).
- **Weekly Confirmed Adult COVID-19 Admissions:** Mean `8.69`, Median `0.0`, p75 `10.0`, p95 `37.0`, p99 `84.0`, Max `1,144`, **Skewness `8.20`**.
- **Facility Heterogeneity:** Hospital bed capacity spans from small Critical Access Hospitals (`<50` beds) to Very Large urban Short-Term medical centers (`500+` beds), confirming that global thresholds without facility stratification are inappropriate.

![National Temporal Admissions and Occupancy](../outputs/figures/fig05_temporal_admissions_and_occupancy.png)

---

## 10. Feature Engineering (Zero-Leakage Gold Layer)

We engineered a focused set of domain-grounded features (`outputs/tables/feature_dictionary.csv`):
- **Capacity & Utilization:** `inpatient_occupancy_pct`, `adult_inpatient_occupancy_pct`, `icu_occupancy_pct`, `available_inpatient_beds_avg`, `available_icu_beds_avg`, `covid_inpatient_share_pct`, `covid_icu_share_pct`, `covid_ed_share_pct`, and size-normalized `covid_admissions_per_100_beds`.
- **Strictly Past-Only Temporal Features:** Grouped by `hospital_pk` and sorted by `collection_week`, every series was shifted by 1 week (`shift(1)`) **before** computing 4-, 8-, and 12-week rolling medians, 8-week rolling MADs, signed deviations (`dev_roll8_*`), week-over-week deltas, and `prior_high_pressure_streak`.
- **Anti-Leakage Verification:** An automated unit test perturbed a hospital's final week by `+10,000` admissions and confirmed bit-for-bit equality across all prior weeks (`t < T`).

---

## 11. Statistical Anomaly Detection

Three complementary statistical methods were implemented in Notebook 05 (`outputs/tables/statistical_methods_summary.csv`):

| Method | Flagged Hospital-Weeks | % of Panel | Unique Hospitals Flagged |
| :--- | ---: | ---: | ---: |
| Stratified IQR (`1.5×`, `subtype × size`) | 35,885 | 3.884% | 3,141 |
| Hospital Robust Z-Score (`|Z| > 3.5`, `MAD > 0`) | 28,383 | 3.072% | 2,645 |
| Past-Only Temporal Rolling (8w, `Z > 3.5`) | 30,336 | 3.283% | 4,211 |
| Any Statistical Method (`≥ 1`) | 68,697 | 7.436% | 4,505 |
| **Consensus Statistical (`≥ 2` methods)** | **20,855** | **2.257%** | **2,713** |
| Unanimous Statistical (All 3 methods) | 5,052 | 0.547% | 1,543 |

Rolling-window sensitivity (4 vs. 8 vs. 12 weeks) showed admission spike flags increasing smoothly from `9,998` (1.08%) at 4 weeks to `14,234` (1.54%) at 8 weeks and `15,878` (1.72%) at 12 weeks, confirming 8 weeks as a balanced medium-term baseline.

![Statistical Anomalies Over Time](../outputs/figures/fig10_statistical_anomalies_over_time.png)

---

## 12. Machine Learning Methodology

- **Primary Model — Isolation Forest:** Fitted on **10 non-redundant operational and temporal features** (`inpatient_occupancy_pct`, `icu_occupancy_pct`, `covid_admissions_per_100_beds`, `covid_inpatient_share_pct`, `wow_inpatient_occ_change`, `wow_icu_occ_change`, `wow_covid_adm_change`, `dev_roll8_inpatient_occ`, `dev_roll8_covid_adm`, `dev_roll8_avail_beds`) with `n_estimators=150`, `max_samples=256`, `random_state=42`, and median imputation for secondary missing features (`icu_occupancy_pct`, suppressed COVID shares). Scored **803,777 eligible hospital-weeks** in **29.31 seconds** (166.8 MB peak traced RAM), flagging `8,038` (1%), `16,076` (2% primary), and `40,189` (5%) observations.
- **Secondary Comparator — Local Outlier Factor (LOF):** Applied (`n_neighbors=35`, `contamination=0.02`, `RobustScaler`) on a geographically and temporally stratified sample of **50,001 hospital-weeks** (2.39 seconds). LOF showed low Jaccard overlap (`0.066`) with Isolation Forest because LOF targets *local* low-density pockets rather than *global* extreme operational surges, whereas Stratified IQR (`0.2766`) and Robust Z-Score (`0.2119`) aligned strongly with Isolation Forest.

![Admissions vs Occupancy Isolation Forest Anomalies](../outputs/figures/fig12_admissions_vs_occupancy_anomalies.png)

---

## 13. Validation Framework & Experimental Results

### A. Evidence-Based Anomaly Classification (RQ3)
Combining all 4 full-panel detectors with Silver reporting-quality flags (`outputs/tables/final_anomaly_summary.csv`):

| Anomaly Category | Hospital-Weeks | % of Panel | Unique Hospitals | Median Inp. Occ % | Median ICU Occ % | Median COVID Adm | Median Max Robust Z |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal** | 851,073 | 92.12% | 5,155 | 66.67% | 77.25% | 0.0 | 0.16 |
| **Category 1: Operational Anomaly** | **24,174** | **2.62%** | **3,064** | **83.08%** | **89.69%** | **52.0** | **4.55** |
| **Category 2: Reporting / Data-Quality** | **2,214** | **0.24%** | **611** | **94.81%** | **92.53%** | **12.0** | **1.96** |
| **Category 3: Requires Further Investigation** | **46,433** | **5.03%** | **4,492** | **77.40%** | **83.74%** | **18.0** | **1.79** |

![Model Agreement and Evidence Categories](../outputs/figures/fig13_model_agreement_and_categories.png)

### B. Controlled Synthetic Anomaly Validation
Injecting controlled shocks into `20,000` clean normal hospital-weeks (`outputs/tables/synthetic_validation_results.csv`):

| Scenario | Magnitude | Temporal Robust Z Recall | Isolation Forest Recall | Hybrid (Temporal OR IF) Recall |
| :--- | :--- | ---: | ---: | ---: |
| COVID Admissions Surge | Moderate (+25) | 61.66% | 14.23% | **65.23%** |
| COVID Admissions Surge | Severe (+60) | 85.65% | 76.50% | **93.36%** |
| COVID Admissions Surge | Extreme (+120) | 94.64% | 97.52% | **99.52%** |
| Inpatient Occupancy Spike | Moderate (+18 pp) | 60.37% | 2.76% | **61.60%** |
| Inpatient Occupancy Spike | Severe (+30 pp) | 86.51% | 15.63% | **88.74%** |
| Inpatient Occupancy Spike | Extreme (+45 pp) | 94.56% | 40.31% | **96.45%** |
| Available Beds Drop | Moderate (-30 beds) | 60.28% | 0.65% | **60.52%** |
| Available Beds Drop | Severe (-70 beds) | 89.28% | 2.54% | **89.58%** |
| Available Beds Drop | Extreme (-140 beds) | 97.71% | 4.23% | **97.83%** |

*Key Insight:* Isolation Forest excels when multiple correlated dimensions surge simultaneously (97.52% recall on extreme COVID admission surges), whereas single-dimension occupancy or bed-capacity shocks are diluted in 10-dimensional feature space—proving empirically why pairing Isolation Forest with past-only temporal statistical detectors is essential.

![Synthetic Validation Sensitivity](../outputs/figures/fig16_synthetic_validation_sensitivity.png)

---

## 14. Geographical & Temporal Analysis (RQ2)

- **Geographical Concentration (Normalized by Reporting Hospital-Weeks):** Among U.S. states with ≥10 hospitals (`outputs/tables/state_anomaly_summary.csv`), the highest Category 1 operational anomaly rates occurred in **Arizona (5.38%)**, **Florida (5.15%)**, **Maryland (4.20%)**, **South Carolina (4.07%)**, **Georgia (4.04%)**, **New Jersey (4.00%)**, and **California (3.93%)**.
- **Localized Reporting Artifacts:** Category 2 reporting/data-quality anomaly rates were disproportionately concentrated in **Georgia (1.716%, 449 hospital-weeks)** and **Kentucky (0.764%, 139 hospital-weeks)**, indicating localized submission/definition inconsistencies rather than purely clinical strain.
- **Temporal Concentration:** Operational anomalies clustered tightly around major national respiratory waves (Winter 2020–21, Delta Fall 2021, Omicron Winter 2021–22, and subsequent winter peaks) rather than occurring uniformly at random.

![State Anomaly Rates and Temporal Heatmap](../outputs/figures/fig14_state_anomaly_rates_and_heatmap.png)

---

## 15. Persistence & Top Hospitals Warranting Investigation (RQ4)

Defining persistent hospitals as those with `≥ 5` Category 1 operational anomaly weeks or `≥ 3` consecutive operational anomaly weeks, **top recurring facilities** (`outputs/tables/top_anomalous_hospitals.csv`) experienced sustained multi-week pressure rather than isolated spikes—for example:
- `450677` (TX, Medium Short Term): **61** Category 1 weeks, max consecutive streak **22 weeks**, peak COVID admissions `586`, peak Robust Z `11.53`.
- `370056` (OK, Medium Short Term): **54** Category 1 weeks, max consecutive streak **24 weeks**, mean occupancy `97.55%` during anomalies.
- `520021` (WI, Medium Short Term): **49** Category 1 weeks, max consecutive streak **30 weeks**, peak Robust Z `15.06`.
- `180040` (KY, Very Large Short Term): **42** Category 1 weeks, max consecutive streak **21 weeks**, peak COVID admissions `735`.

![Hospital Persistence and Example Timeline](../outputs/figures/fig15_hospital_persistence_and_timeline.png)

---

## 16. Advanced Anomaly Insights (Notebook 08 Extensions)

Using additional verified fields from the 94-column HHS dataset (`inpatient_beds_7_day_avg` denominator shifts, COVID-19 ED visits, confirmed Influenza hospitalizations, county `fips_code`, and `is_metro_micro`), Notebook 08 uncovered four deeper operational and epidemiological anomaly patterns:

### A. Demand-Driven vs. Supply/Staffing-Contraction Occupancy Anomalies
Decomposing `13,783` high-occupancy (`>=80%`) Category 1 operational anomalies (`outputs/tables/adv_demand_vs_capacity_drivers.csv`) revealed that not all occupancy spikes are caused by rising patient counts:
- **Sustained High-Occupancy Baseline:** `8,124` weeks (`58.94%`, `1,429` hospitals) — chronically high occupancy (`91.05%` median).
- **Demand-Driven Patient Surges:** `3,776` weeks (`27.40%`, `1,204` hospitals) — occupied beds jumped `+17.54%` median vs. past 8-week baseline.
- **Supply / Staffing-Contraction Driven:** `1,374` weeks (`9.97%`, `646` hospitals) — occupied beds actually *fell* (`-2.45%` median), while **staffed beds collapsed by `-27.54%` median**, pushing occupancy to `92.44%`.
- **Compound (Surge + Capacity Drop):** `509` weeks (`3.69%`, `318` hospitals) — simultaneous `+21.52%` patient surge and `-28.00%` staffed-bed drop.

![Demand vs Staffing Contraction Drivers](../outputs/figures/fig17_demand_vs_capacity_contraction.png)

### B. Emergency Department (ED) Visits as a 1–2 Week Early-Warning Signal
Evaluating `75,680` facility-level COVID-19 ED visit spike events (`>= +50%` vs. past 8-week median and `>= 20` visits, `outputs/tables/adv_ed_early_warning_lift.csv`) confirmed strong lead-lag predictive lift:
- **Same Week (`t`):** `12.72%` Category 1 operational anomaly rate (**4.85×** baseline `2.62%`).
- **Next Week (`t + 1`):** `14.33%` (**5.47×** risk lift).
- **Two Weeks Later (`t + 2`):** `14.57%` (**5.56×** risk lift).

![ED Early-Warning Lead-Lag and Lift](../outputs/figures/fig18_ed_early_warning_lead_lag.png)

### C. Compound Respiratory ("Tripledemic") Surges: COVID-19 + Influenza
Across October 2021 – February 2024 (`outputs/tables/adv_respiratory_regime_summary.csv`), **10,444 hospital-weeks** (`1,081` hospitals) experienced simultaneous COVID-19 (`>=10` daily avg) and Influenza (`>=5` daily avg) surges, reaching the **highest median utilization of any regime**: **87.00% inpatient occupancy** and **85.27% adult ICU occupancy** (vs. `63.81%` / `75.00%` at low baseline).

![COVID-19 vs Influenza Compound Surges](../outputs/figures/fig19_covid_influenza_compound_surges.png)

### D. County-Level Simultaneous Saturation & Metro vs. Rural Spillover
Grouping hospitals by county `fips_code` (`outputs/tables/adv_county_saturation_summary.csv`) identified **342 unique counties** experiencing multi-hospital simultaneous saturation (`>=2` hospitals and `>=50%` of reporting county facilities simultaneously in Category 1 operational anomaly), eliminating local inter-hospital transfer buffers. Top recurring saturated counties include `FIPS 26147` (MI, 25 wks), `FIPS 48027` (TX, 24 wks, median occ `93.28%`), `FIPS 48251` (TX, 23 wks), and `FIPS 12083` (FL, 19 wks, median occ `93.02%`).

![County Saturation and Metro vs Rural Waves](../outputs/figures/fig20_county_saturation_and_metro_rural.png)

---

## 17. Discussion & Recommendations

1. **Adopt Hybrid Multi-Method Consensus Monitoring:** Neither statistical baselines nor Isolation Forest alone is sufficient. Combining hospital-specific past-only temporal baselines with multivariate Isolation Forest achieves >93% synthetic sensitivity on severe surges while dramatically reducing false alarms via multi-method consensus.
2. **Audit Reporting Quality Before Escalation:** Healthcare authorities should automatically cross-check logical consistency (`COVID census <= occupied beds`), weekly coverage (`>= 5` days), and series alignment before treating a statistical spike as an emergency. State-level audits in high-Category-2 jurisdictions (e.g., GA, KY) could resolve recurring submission discrepancies.
3. **Prioritize Persistent Facilities:** Triage protocols should prioritize hospitals exhibiting multi-week consecutive operational streaks (`>= 3` consecutive weeks) alongside high occupancy (`> 85%`) and rising COVID admissions.

---

## 18. Limitations & Future Work

- **Absence of Ground-Truth Labels:** The HHS dataset contains no verified labels of "true hospital crisis" vs. "data entry error." Statistical and ML anomalies are screening signals, not confirmed operational failures.
- **Privacy Suppression Censoring (`-999999`):** Counts of 1–3 patients are systematically censored, disproportionately affecting small and rural Critical Access Hospitals.
- **Historical & Reporting Evolution:** Some fields (e.g., `total_beds`, influenza co-infection) were added or phased out during 2020–2024, and the Friday-to-Sunday anchor shift required excluding 774,440 legacy Friday rows from the Silver panel.
- **Future Work:** Incorporate county-level demographic/wastewater surveillance data, evaluate probabilistic forecasting models (e.g., Prophet/ETS prediction intervals), and extend to multi-pathogen respiratory surge detection (COVID-19 + Influenza + RSV).

---

## 19. Conclusion

This project demonstrates that rigorous data engineering—starting with raw schema verification, resolving the overlapping Friday/Sunday reporting series, and preserving privacy-suppression metadata—is just as decisive as model selection in Big Data Analytics. By uniting Polars/Parquet processing, leak-free temporal feature engineering, robust statistical baselines, and Isolation Forest within a transparent 3-category validation framework, we successfully isolated **24,174 high-confidence operational anomalies** and **2,214 reporting anomalies** across nearly one million U.S. hospital-week reports.

---

## 20. References

1. U.S. Department of Health and Human Services (HHS) / Centers for Disease Control and Prevention (CDC). *COVID-19 Reported Patient Impact and Hospital Capacity by Facility*. HealthData.gov. https://healthdata.gov/
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. Proceedings of the 2008 Eighth IEEE International Conference on Data Mining (ICDM), 413–422.
3. Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). *LOF: Identifying Density-Based Local Outliers*. Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data, 93–104.
4. Iglewicz, B., & Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. ASQC Basic References in Quality Control, Vol. 16.
