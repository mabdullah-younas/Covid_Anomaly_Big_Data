# Data Dictionary — COVID-19 Reported Patient Impact and Hospital Capacity by Facility

**Source:** U.S. Department of Health and Human Services (HHS) / CDC NHSN, HealthData.gov  
**Local Raw File:** `data/raw/covid_hospital_capacity_raw.csv`  
**Verified Dimensions:** 1,698,334 rows × 94 columns (Raw / Bronze); 923,894 rows × 94 columns in the Sunday-anchored Silver panel (`2020-08-02` to `2024-02-18`).

> **Important Note on HHS Conventions:**
> - **`-999999` / `-999999.0` (Privacy Suppression):** Official HHS sentinel replacing non-zero counts `< 4` (i.e., 1–3 patients) to protect patient privacy. It is **not** zero and **not** a missing report.
> - **`*_7_day_sum` vs. `*_7_day_avg` vs. `*_7_day_coverage`:** For each bed/occupancy/census metric, HHS provides the 7-day sum across reported days in the week, the number of days reported (`0–7`, `coverage`), and the 7-day average (`sum / coverage`). Note that `avg` can be suppressed (`-999999.0`) when `sum / coverage < 4` even if `sum` is visible (e.g., `sum = 21`, `coverage = 7`, `avg = 3.0 -> -999999.0`).
> - **`previous_day_*` Admissions:** Weekly sum of daily "previous day" admission or ED visit counts reported over the 7-day collection week.

---

## 1. Facility Identifiers, Geography & Reporting Metadata (12 Columns)

| # | Column Name | Bronze Dtype | Raw Null % | Description |
|---:|---|---|---:|---|
| 1 | `hospital_pk` | `String` | 0.00% | Primary key uniquely identifying each hospital facility (preserves leading zeros; includes 6-char CCN-like IDs and 36/64-char hashed IDs). |
| 2 | `state` | `String` | 0.00% | Two-letter U.S. state or territory code (56 values: 50 states + DC, AS, GU, MP, PR, VI). |
| 3 | `ccn` | `String` | 0.14% | CMS Certification Number (6-character facility identifier; preserves leading zeros; null for non-CMS facilities). |
| 4 | `hospital_name` | `String` | 0.00% | Reported facility name (5,239 unique names; multiple facilities can share a name across locations). |
| 5 | `address` | `String` | 0.05% | Street address of the facility. |
| 6 | `city` | `String` | 0.04% | City where the facility is located. |
| 7 | `zip` | `String` | 0.00% | 5-digit ZIP code (preserves leading zeros). |
| 8 | `hospital_subtype` | `String` | 0.00% | Facility classification: `Short Term`, `Critical Access Hospitals`, `Long Term`, `Childrens Hospitals`. |
| 9 | `fips_code` | `String` | 0.09% | 5-digit county Federal Information Processing Standards (FIPS) code (preserves leading zeros). |
| 10 | `publication_date` | `Date` | 0.00% | Date the HHS data snapshot was published (`2024-03-08` for Sunday series; `2023-06-23` and earlier for legacy Friday series). |
| 11 | `collection_week` | `Date` | 0.00% | Start date of the 7-day reporting week (`2020-07-31` to `2024-02-18`). Raw file contains both Sunday-anchored (186 weeks) and legacy Friday-anchored (150 weeks) series. |
| 12 | `is_metro_micro` | `Boolean` | 0.00% | Indicator of whether the facility is located in a Census Metropolitan or Micropolitan Statistical Area (`True` / `False`). |

---

## 2. Bed Capacity, Occupancy & Patient Census — 7-Day Sums (19 Columns)

All columns below are `Float64` in Bronze (due to nulls) and represent the sum of daily reported values across the collection week.

| # | Column Name | Raw Null % | Sentinel `-999999` % | Description |
|---:|---|---:|---:|---|
| 13 | `total_beds_7_day_sum` | 27.15% | 0.01% | Sum of total hospital beds (inpatient + outpatient/overflow/other) reported during the week. Phased out/optional in later reporting periods. |
| 14 | `all_adult_hospital_beds_7_day_sum` | 27.86% | 0.01% | Sum of all adult hospital beds (inpatient + other adult beds). |
| 15 | `all_adult_hospital_inpatient_beds_7_day_sum` | 0.69% | 0.02% | Sum of staffed adult inpatient beds. |
| 16 | `inpatient_beds_used_7_day_sum` | 0.55% | 0.47% | Sum of all occupied inpatient beds (adult + pediatric). |
| 17 | `all_adult_hospital_inpatient_bed_occupied_7_day_sum` | 0.41% | 0.52% | Sum of occupied adult inpatient beds. |
| 18 | `total_adult_patients_hosp_confirmed_suspected_covid_7d_sum` | 6.36% | 7.53% | Sum of hospitalized adult patients with confirmed or suspected COVID-19. |
| 19 | `total_adult_patients_hospitalized_confirmed_covid_7_day_sum` | 0.33% | 8.05% | Sum of hospitalized adult patients with laboratory-confirmed COVID-19. |
| 20 | `total_pediatric_patients_hosp_confirmed_suspected_covid_7d_sum` | 6.36% | 5.62% | Sum of hospitalized pediatric patients with confirmed or suspected COVID-19. *(Contains 1 raw negative error: `-1.0`)* |
| 21 | `total_pediatric_patients_hospitalized_confirmed_covid_7_day_sum` | 0.38% | 4.04% | Sum of hospitalized pediatric patients with confirmed COVID-19. |
| 22 | `inpatient_beds_7_day_sum` | 0.56% | 0.01% | Sum of total staffed inpatient beds (adult + pediatric). |
| 23 | `total_icu_beds_7_day_sum` | 0.25% | 0.24% | Sum of total staffed ICU beds (adult + pediatric). |
| 24 | `total_staffed_adult_icu_beds_7_day_sum` | 1.27% | 0.25% | Sum of staffed adult ICU beds. |
| 25 | `icu_beds_used_7_day_sum` | 1.22% | 1.63% | Sum of all occupied ICU beds (adult + pediatric). |
| 26 | `staffed_adult_icu_bed_occupancy_7_day_sum` | 1.25% | 1.64% | Sum of occupied staffed adult ICU beds. |
| 27 | `staffed_icu_adult_patients_confirmed_suspected_covid_7d_sum` | 6.63% | 7.74% | Sum of adult ICU patients with confirmed or suspected COVID-19. |
| 28 | `staffed_icu_adult_patients_confirmed_covid_7_day_sum` | 1.25% | 7.94% | Sum of adult ICU patients with confirmed COVID-19. |
| 29 | `total_patients_hospitalized_confirmed_influenza_7_day_sum` | 10.28% | 5.93% | Sum of hospitalized patients with confirmed influenza (added later in reporting). |
| 30 | `icu_patients_confirmed_influenza_7_day_sum` | 10.30% | 2.70% | Sum of ICU patients with confirmed influenza. |
| 31 | `total_patients_hosp_confirmed_influenza_and_covid_7d_sum` | 42.86% | 1.12% | Sum of hospitalized patients co-infected with confirmed influenza and COVID-19. |

---

## 3. 7-Day Reporting Coverage Indicators (19 Columns)

All 19 columns are `Int8` (`0` to `7`, `0.00%` nulls, `0.00%` sentinels) indicating how many days during the 7-day collection week the facility reported the corresponding metric in Section 2:

32. `total_beds_7_day_coverage`
33. `all_adult_hospital_beds_7_day_coverage`
34. `all_adult_hospital_inpatient_beds_7_day_coverage`
35. `inpatient_beds_used_7_day_coverage`
36. `all_adult_hospital_inpatient_bed_occupied_7_day_coverage`
37. `total_adult_patients_hosp_confirmed_suspected_covid_7d_cov`
38. `total_adult_patients_hospitalized_confirmed_covid_7_day_coverage`
39. `total_pediatric_patients_hosp_confirmed_suspected_covid_7d_cov`
40. `total_pediatric_patients_hosp_confirmed_covid_7d_cov`
41. `inpatient_beds_7_day_coverage`
42. `total_icu_beds_7_day_coverage`
43. `total_staffed_adult_icu_beds_7_day_coverage`
44. `icu_beds_used_7_day_coverage`
45. `staffed_adult_icu_bed_occupancy_7_day_coverage`
46. `staffed_icu_adult_patients_confirmed_suspected_covid_7d_cov`
47. `staffed_icu_adult_patients_confirmed_covid_7_day_coverage`
48. `total_patients_hospitalized_confirmed_influenza_7_day_coverage`
49. `icu_patients_confirmed_influenza_7_day_coverage`
50. `total_patients_hosp_confirmed_influenza_and_covid_7d_cov`

---

## 4. Admissions & Emergency Department Visits — 7-Day Sums (25 Columns)

All columns are `Float64` in Bronze.

| # | Column Name | Raw Null % | Sentinel % | Description |
|---:|---|---:|---:|---|
| 51 | `previous_day_admission_adult_covid_confirmed_7_day_sum` | 0.16% | 22.44% | **Primary COVID-19 adult admissions metric:** 7-day sum of previous-day confirmed COVID-19 adult admissions. |
| 52–60 | `previous_day_admission_adult_covid_confirmed_{18_19,20_29,30_39,40_49,50_59,60_69,70_79,80plus,unknown}_7_day_sum` | 0.98–3.32% | 2.01–25.86% | Age-stratified 7-day sums of confirmed COVID-19 adult admissions. *(4 columns contain 1 raw negative error each, min `-18.0` in `50_59`.)* |
| 61 | `previous_day_admission_pediatric_covid_confirmed_7_day_sum` | 0.83% | 5.36% | 7-day sum of confirmed COVID-19 pediatric admissions. |
| 62 | `previous_day_covid_ed_visits_7_day_sum` | 6.47% | 7.19% | 7-day sum of emergency department visits with confirmed/suspected COVID-19. |
| 63 | `previous_day_admission_adult_covid_suspected_7_day_sum` | 5.37% | 13.03% | 7-day sum of suspected COVID-19 adult admissions. |
| 64–72 | `previous_day_admission_adult_covid_suspected_{18_19,20_29,30_39,40_49,50_59,60_69,70_79,80plus,unknown}_7_day_sum` | 7.24–9.59% | 1.22–11.52% | Age-stratified 7-day sums of suspected COVID-19 adult admissions. *(2 columns contain 1 raw negative error each: `-1.0`.)* |
| 73 | `previous_day_admission_pediatric_covid_suspected_7_day_sum` | 7.16% | 4.45% | 7-day sum of suspected COVID-19 pediatric admissions. |
| 74 | `previous_day_total_ed_visits_7_day_sum` | 6.19% | 0.24% | 7-day sum of all emergency department visits. |
| 75 | `previous_day_admission_influenza_confirmed_7_day_sum` | 10.30% | 8.14% | 7-day sum of confirmed influenza hospital admissions. |

---

## 5. Bed Capacity, Occupancy & Patient Census — 7-Day Averages (19 Columns)

Columns 76–94 are the exact 7-day average (`sum / coverage`) counterparts of columns 13–31 (`Float64` in Bronze):

| # | Column Name | Raw Null % | Sentinel % | Core Role in Project |
|---:|---|---:|---:|---|
| 76 | `total_beds_7_day_avg` | 27.15% | 0.09% | Auxiliary (high null rate; phased out) |
| 77 | `all_adult_hospital_beds_7_day_avg` | 27.86% | 0.16% | Auxiliary (high null rate; phased out) |
| 78 | `all_adult_hospital_inpatient_beds_7_day_avg` | 0.69% | 0.52% | **Core denominator** for adult inpatient occupancy |
| 79 | `inpatient_beds_used_7_day_avg` | 0.55% | 8.12% | **Core numerator** for total inpatient occupancy |
| 80 | `all_adult_hospital_inpatient_bed_occupied_7_day_avg` | 0.41% | 8.37% | **Core numerator** for adult inpatient occupancy |
| 81 | `total_adult_patients_hosp_confirmed_suspected_covid_7d_avg` | 6.36% | 31.50% | Secondary COVID-19 inpatient census |
| 82 | `total_adult_patients_hospitalized_confirmed_covid_7_day_avg` | 0.33% | 33.96% | **Core COVID-19 adult inpatient census** |
| 83 | `total_pediatric_patients_hosp_confirmed_suspected_covid_7d_avg` | 6.36% | 10.70% | Secondary pediatric COVID-19 census *(1 raw error: `-0.1`)* |
| 84 | `total_pediatric_patients_hospitalized_confirmed_covid_7_day_avg` | 0.38% | 7.94% | Pediatric confirmed COVID-19 census |
| 85 | `inpatient_beds_7_day_avg` | 0.56% | 0.38% | **Core denominator** for total inpatient occupancy & hospital size |
| 86 | `total_icu_beds_7_day_avg` | 0.25% | 5.05% | Total ICU bed capacity |
| 87 | `total_staffed_adult_icu_beds_7_day_avg` | 1.27% | 5.07% | **Core denominator** for adult ICU occupancy |
| 88 | `icu_beds_used_7_day_avg` | 1.22% | 12.38% | Total ICU occupied beds |
| 89 | `staffed_adult_icu_bed_occupancy_7_day_avg` | 1.25% | 12.54% | **Core numerator** for adult ICU occupancy |
| 90 | `staffed_icu_adult_patients_confirmed_suspected_covid_7d_avg` | 6.63% | 30.15% | Secondary COVID-19 ICU census |
| 91 | `staffed_icu_adult_patients_confirmed_covid_7_day_avg` | 1.25% | 30.28% | **Core COVID-19 adult ICU census** |
| 92 | `total_patients_hospitalized_confirmed_influenza_7_day_avg` | 10.28% | 14.70% | Context / respiratory co-circulation |
| 93 | `icu_patients_confirmed_influenza_7_day_avg` | 10.30% | 5.47% | Context / respiratory co-circulation |
| 94 | `total_patients_hosp_confirmed_influenza_and_covid_7d_avg` | 42.86% | 2.22% | Context (high missingness) |

---

## 6. Documented Schema Ambiguities & Caveats

1. **Occupancy > 100%:** `inpatient_beds_used_7_day_avg` can legitimately exceed `inpatient_beds_7_day_avg` during emergency surge overflow (e.g., temporary hallway/surge beds not counted in baseline staffed beds) or when numerator and denominator have different `7_day_coverage` counts within the same week. Ratios > 100% are therefore investigated rather than automatically deleted.
2. **Pediatric vs. Adult Scope:** `inpatient_beds_7_day_avg` and `inpatient_beds_used_7_day_avg` cover all ages, whereas `all_adult_hospital_inpatient_*` and `staffed_adult_icu_*` cover adults only. Ratios must always pair compatible numerator/denominator pairs.
3. **Admissions Denominator:** The dataset does **not** include an "all-cause total hospital admissions" column (only COVID-19 admissions, influenza admissions, and total ED visits `previous_day_total_ed_visits_7_day_sum`). Therefore, we compute COVID-19 ED visit share (`covid_ed_visits / total_ed_visits`) and COVID-19 inpatient census share (`confirmed_covid_adult / adult_inpatient_occupied`), rather than an unsupported COVID-19 admission share.
