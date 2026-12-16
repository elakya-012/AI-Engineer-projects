# PRCP-1023 Johns Hopkins COVID-19 Forecasting (India)

Capstone 3 | Domain: Healthcare | Language: Python

Forecasting COVID-19 confirmed cases and deaths for India using the Johns Hopkins CSSE dataset, comparing six time-series and machine learning models, and turning the forecast into suggestions for the government health department.

---

## Problem Statement

Health departments need to know how many COVID-19 cases and deaths to expect in the coming weeks so they can prepare beds, oxygen, staff and medical supplies in advance.

The project has three tasks:

1. **Task 1:** Prepare a complete data analysis report on the given data.
2. **Task 2:** Fix a prediction period and build a model to forecast cases and deaths for a specific country.
3. **Task 3:** Give suggestions to the health department based on the predictions.

Two reports are also required: a **Model Comparison Report** (best model for production) and a **Report on Challenges** faced.

---

## Dataset

Johns Hopkins University CSSE COVID-19 data repository (global time series).

| File | Content |
|---|---|
| `time_series_covid19_confirmed_global.csv` | Cumulative confirmed cases by country/province and date |
| `time_series_covid19_deaths_global.csv` | Cumulative deaths by country/province and date |
| `time_series_covid19_recovered_global.csv` | Cumulative recoveries (not used in this project) |

- Period covered: 22 Jan 2020 to 20 Sep 2020 (243 days after cleaning)
- 188 countries, one row per country or province, one column per date

---

## Approach

### 1. Data preparation
- Loaded the confirmed and deaths files and converted the date columns to a proper daily index.
- Checked missing values, duplicates and decreasing cumulative counts.
- Summed all India rows into one national series and converted cumulative totals into daily new cases and deaths.
- Set negative values caused by source corrections to 0.
- Removed the last day, which was not updated in the source (cumulative total unchanged, giving a false 0).
- Created a 7-day rolling average to remove weekly reporting noise.

### 2. Data analysis (Task 1)
- Cumulative and daily trends, peak days and monthly totals
- Day-of-week reporting pattern
- Case fatality rate over time
- Delay between cases and deaths (weekly changes, lag search)
- Weekly growth rate
- Comparison with the top 10 countries by confirmed cases

### 3. Forecasting (Task 2)
- Prediction period fixed at **30 days**.
- Validation: last 30 days hold-out test plus a 4-window rolling origin validation.
- Metrics: MAE, RMSE, MAPE.
- Models compared: Naive baseline, Holt-Winters, ARIMA(5,1,2), Ridge Regression, Random Forest, Gradient Boosting (the machine learning models use 14 lag features and recursive forecasting).

### 4. Recommendations (Task 3)
Generated from the forecast trend, the case fatality rate and the delay between cases and deaths.

---

## Results

### Model comparison

| Model | Test RMSE | CV RMSE | CV MAPE % |
|---|---|---|---|
| **Holt-Winters** | 11,230 | **6,069** | **9.51** |
| ARIMA(5,1,2) | 12,338 | 6,919 | 9.59 |
| Ridge Regression | 12,306 | 9,565 | 14.52 |
| Naive (last value) | 19,731 | 13,557 | 30.31 |
| Gradient Boosting | 19,797 | 13,574 | 30.33 |
| Random Forest | 20,096 | 13,937 | 31.56 |

**Best model: Holt-Winters.** It had the lowest error in the rolling validation and on the last-30-day test. Random Forest and Gradient Boosting performed no better than the naive baseline because tree models cannot predict values above those seen in training, so they flatten out while cases keep rising.

### Key findings (India)
- 5,487,580 confirmed cases and 87,882 deaths, case fatality rate 1.60%
- Peak of the 7-day average of daily cases: 93,199 on 16 Sep 2020
- Peak of the 7-day average of daily deaths: 1,168 on 15 Sep 2020
- August 2020 was the month with the most cases and deaths
- Weekly case growth slowed from over 100% in March and April to almost 0% in September
- Changes in deaths follow changes in cases with a delay of about 9 days

### 30-day forecast (21 Sep to 20 Oct 2020)
- Daily cases ease slowly from about 91,000 to about 80,000
- About 2.56 million new cases and about 37,000 deaths expected in the 30 days

---

## Suggestions to the Health Department

- Keep surveillance and testing running; do not scale down too early.
- Keep reserve bed and oxygen capacity ready for a sudden rise.
- Plan medicines, staff and mortuary capacity for the expected deaths.
- Use the 9-day delay between cases and deaths as an early warning for hospital load.
- Prioritise booster doses for the elderly and high-risk groups.
- Re-run the forecast weekly and retrain the model as new data arrives.

---

## Challenges and Solutions (summary)

| Challenge | Solution |
|---|---|
| Cumulative data across hundreds of date columns | Converted to daily values with `diff()` |
| Negative daily values from source corrections | Clipped at 0 |
| Last day not updated in the source | Detected and removed |
| Weekly reporting noise | 7-day rolling average |
| One-day jump of about 2,000 deaths in mid-June (data correction) | Used the 7-day average, kept the data unchanged |
| Trending, non-stationary data | ARIMA differencing, damped trend, time-based split |
| Data leakage risk | Trained only on earlier dates, rolling origin validation |
| Tree models cannot go above the training range | Compared with statistical and linear models |
| Noisy death delay estimate | Used weekly changes and searched lags from day 1 |

The full list of 15 challenges is in the notebook.

---

## Tech Stack

- Python, Jupyter Notebook / Google Colab
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn (Ridge, Random Forest, Gradient Boosting, error metrics)
- statsmodels (ARIMA, Holt-Winters)

---

## How to Run

1. Clone the repository and open `PRCP-1023-JohnsHopkinsCovid19-1.ipynb` in Jupyter or Google Colab.
2. Put the three `time_series_covid19_*_global.csv` files in a folder.
3. Set `DATA_DIR` in the "Locate the Dataset Files" cell to that folder (`/content` in Colab).
4. Install the libraries if needed:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
   ```
5. Run all cells (Kernel, then Restart & Run All).

---

## Project Structure

```
.
├── PRCP-1023-JohnsHopkinsCovid19-1.ipynb   # Full analysis, models, reports
├── time_series_covid19_confirmed_global.csv
├── time_series_covid19_deaths_global.csv
├── time_series_covid19_recovered_global.csv
└── README.md
```

---

## Limitations

- The model uses only past case counts. It cannot see new variants, policy changes, vaccination or mobility.
- Forecasts beyond 2 to 4 weeks should be treated with caution.
- Confirmed cases depend on testing levels, so they undercount true infections.
- The data ends on 20 Sep 2020, so the results describe the first wave only.

---

## Author

Elakya
