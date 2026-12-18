# Project Progress Log

**Project:** Anomaly Detection in US Hospital Demand and Capacity (2020–2024)  
**Repository Root:** `BDA_Covid_Project/`  
**Status:** All 11 Phases Completed & Verified

---

- **Phase 1 — Workspace Inspection & Raw Dataset Assessment (Completed):** Verified `covid_hospital_capacity_raw.csv` (`630.31 MB`, `1,698,334 × 94`), discovered overlapping Friday vs. Sunday weekly series, 63 columns with `-999999` privacy sentinels, 8 non-sentinel negative cells, and leading-zero IDs.
- **Phase 2 & 3 — Environment Setup, Bronze Parquet & Notebook 01 (Completed):** Moved raw CSV to `data/raw/`, created `.venv` (Python 3.14.3), `.gitignore`, `config.py`, `requirements.txt`, `data/data_dictionary.md`, `PROJECT_NOTES.md`. Executed `01_data_understanding.ipynb` → generated `hospital_data_bronze.parquet` (`76.29 MB`, 87.9% compression), 4 overview/inventory CSVs, and `fig01–fig03`.
- **Phase 4 — Silver Preprocessing & Notebook 02 (Completed):** Executed `02_data_preprocessing.ipynb` → standardized on consistent Sunday-anchored panel (`923,894 × 116`, 186 consecutive weeks, 5,155 hospitals), converted `-999999` and negative errors to `null` with explicit flags, exported `hospital_data_clean.parquet`, `data_cleaning_audit.csv`, and `fig04`.
- **Phase 5 — Exploratory Data Analysis & Notebook 03 (Completed):** Executed `03_exploratory_analysis.ipynb` → exported `eda_summary_statistics.csv`, `state_level_summary.csv`, `hospital_level_summary.csv`, and `fig05–fig08`.
- **Phase 6 — Gold Feature Engineering & Notebook 04 (Completed):** Executed `04_feature_engineering.ipynb` → engineered capacity, utilization, and strictly past-only 4/8/12-week rolling baselines, passed anti-leakage unit test, exported `hospital_features.parquet` and `feature_dictionary.csv`.
- **Phase 7 — Statistical Anomaly Detection & Notebook 05 (Completed):** Executed `05_statistical_anomalies.ipynb` → Stratified IQR (`35,885`), Hospital Robust Z (`28,383`), Past-Only Temporal Rolling (`30,336`), Consensus (`20,855`), exported `statistical_anomalies.parquet`, summary CSVs, and `fig09–fig10`.
- **Phase 8 — ML Anomaly Detection & Notebook 06 (Completed):** Executed `06_ml_anomaly_detection.ipynb` → Isolation Forest scored `803,777` eligible hospital-weeks in 29.31s (`16,076` at 2% contamination) + Core-6 ablation + LOF on stratified 50,001 sample; exported `isolation_forest_results.parquet`, `model_configuration.csv`, `model_comparison.csv`, and `fig11–fig12`.
- **Phase 9 — Results, Classification & Validation & Notebook 07 (Completed):** Executed `07_results_and_validation.ipynb` → 3-category classification (`24,174` Operational, `2,214` Reporting, `46,433` Investigate), persistence rankings, normalized state/temporal summaries, 20,000-row controlled synthetic validation, threshold sensitivity analysis, exported `final_validated_anomalies.parquet`, 6 final CSV tables, and `fig13–fig16`.
- **Phase 10 — Interactive Dashboard (Completed):** Built & syntax-verified 6-section Streamlit app (`dashboard/app.py`) reading exclusively precomputed Parquet/CSV outputs.
- **Phase 11 — Academic Report & GitHub Documentation (Completed):** Authored complete `report/final_report.md` (all sections grounded in computed numbers) and GitHub-ready `README.md`.
- **Extension — Advanced Anomaly Insights & Dashboard Section G (Completed):** Built and executed `08_advanced_anomaly_insights.ipynb` (Demand vs. Staffing Contraction, ED Early-Warning Lead-Lag, COVID + Influenza Compound Surges, County Simultaneous Saturation & Metro vs. Rural), exported 8 new CSV tables (`adv_*.csv`) and 4 figures (`fig17`–`fig20`), and added Section `G. Advanced Anomaly Insights` (4 sub-tabs) to `dashboard/app.py`.
