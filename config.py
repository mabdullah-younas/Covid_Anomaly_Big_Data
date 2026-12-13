"""
Central configuration for the COVID-19 Hospital Anomaly Detection project.

All file paths are resolved relative to the repository root so the project
remains fully portable and reproducible across machines (including GitHub clones).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Directories
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
ANOMALY_RESULTS_DIR = OUTPUTS_DIR / "anomaly_results"

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
REPORT_DIR = PROJECT_ROOT / "report"

# ---------------------------------------------------------------------------
# Data Layer File Paths (Medallion Architecture)
# ---------------------------------------------------------------------------
RAW_CSV_PATH = RAW_DATA_DIR / "covid_hospital_capacity_raw.csv"
BRONZE_PARQUET_PATH = PROCESSED_DATA_DIR / "hospital_data_bronze.parquet"
CLEAN_PARQUET_PATH = PROCESSED_DATA_DIR / "hospital_data_clean.parquet"
FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "hospital_features.parquet"

# Anomaly Result Outputs
STAT_ANOMALIES_PATH = ANOMALY_RESULTS_DIR / "statistical_anomalies.parquet"
IF_RESULTS_PATH = ANOMALY_RESULTS_DIR / "isolation_forest_results.parquet"
FINAL_ANOMALIES_PATH = ANOMALY_RESULTS_DIR / "final_validated_anomalies.parquet"

# ---------------------------------------------------------------------------
# Reproducibility & Global Parameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
PARQUET_COMPRESSION = "zstd"

# HHS privacy suppression sentinel for non-zero counts < 4
HHS_SENTINEL_VALUE = -999999

# Primary weekly reporting series selected for Silver/Gold analytical panel
# (Avoids double-counting from the legacy Friday-anchored 2020-2023 overlap)
PRIMARY_WEEK_ANCHOR = "Sunday"

# ---------------------------------------------------------------------------
# Explicit Schema Definitions (Verified against actual 94-column CSV)
# ---------------------------------------------------------------------------
ID_STRING_COLS = [
    "hospital_pk",
    "state",
    "ccn",
    "hospital_name",
    "address",
    "city",
    "zip",
    "hospital_subtype",
    "fips_code",
]

DATE_COLS = [
    "publication_date",
    "collection_week",
]

BOOL_COLS = [
    "is_metro_micro",
]

COVERAGE_COLS = [
    "total_beds_7_day_coverage",
    "all_adult_hospital_beds_7_day_coverage",
    "all_adult_hospital_inpatient_beds_7_day_coverage",
    "inpatient_beds_used_7_day_coverage",
    "all_adult_hospital_inpatient_bed_occupied_7_day_coverage",
    "total_adult_patients_hosp_confirmed_suspected_covid_7d_cov",
    "total_adult_patients_hospitalized_confirmed_covid_7_day_coverage",
    "total_pediatric_patients_hosp_confirmed_suspected_covid_7d_cov",
    "total_pediatric_patients_hosp_confirmed_covid_7d_cov",
    "inpatient_beds_7_day_coverage",
    "total_icu_beds_7_day_coverage",
    "total_staffed_adult_icu_beds_7_day_coverage",
    "icu_beds_used_7_day_coverage",
    "staffed_adult_icu_bed_occupancy_7_day_coverage",
    "staffed_icu_adult_patients_confirmed_suspected_covid_7d_cov",
    "staffed_icu_adult_patients_confirmed_covid_7_day_coverage",
    "total_patients_hospitalized_confirmed_influenza_7_day_coverage",
    "icu_patients_confirmed_influenza_7_day_coverage",
    "total_patients_hosp_confirmed_influenza_and_covid_7d_cov",
]

# Core operational columns used for capacity, occupancy, ICU, and admissions analysis
CORE_OPERATIONAL_COLS = [
    "inpatient_beds_7_day_avg",
    "inpatient_beds_used_7_day_avg",
    "all_adult_hospital_inpatient_beds_7_day_avg",
    "all_adult_hospital_inpatient_bed_occupied_7_day_avg",
    "total_staffed_adult_icu_beds_7_day_avg",
    "staffed_adult_icu_bed_occupancy_7_day_avg",
    "total_icu_beds_7_day_avg",
    "icu_beds_used_7_day_avg",
    "total_adult_patients_hospitalized_confirmed_covid_7_day_avg",
    "total_pediatric_patients_hospitalized_confirmed_covid_7_day_avg",
    "staffed_icu_adult_patients_confirmed_covid_7_day_avg",
    "previous_day_admission_adult_covid_confirmed_7_day_sum",
    "previous_day_admission_pediatric_covid_confirmed_7_day_sum",
    "previous_day_covid_ed_visits_7_day_sum",
    "previous_day_total_ed_visits_7_day_sum",
]

# ---------------------------------------------------------------------------
# Modeling & Detection Parameters
# ---------------------------------------------------------------------------
IQR_MULTIPLIER = 1.5
ROBUST_Z_THRESHOLD = 3.5
ROLLING_WINDOWS = [4, 8, 12]
MIN_HOSPITAL_WEEKS_HISTORY = 12
ISOLATION_FOREST_CONTAMINATIONS = [0.01, 0.02, 0.05]
DEFAULT_IF_CONTAMINATION = 0.02
