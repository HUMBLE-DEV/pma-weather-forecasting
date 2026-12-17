# Global Weather Trend Forecasting & Climate Anomaly Analysis

**Author:** Emmanuel Baidoo (Sunyani, Ghana)  
**Track:** Data Science & AI Engineering Intern Assessment

### About PM Accelerator
Product Manager Accelerator (PM Accelerator) is a US-based global AI learning and product development hub featuring award-winning AI products and mentors from companies such as Google, Meta, Apple, and Nvidia. Through hands-on cohorts, PM Accelerator empowers aspiring AI professionals to collaborate across engineering, data science, design, and product management to build real-world AI products.
---

### Mission
By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills.
--- 

## Project Overview
This project builds an end-to-end, leakage-free machine learning and exploratory analysis pipeline on the Kaggle **Global Weather Repository** dataset (41 meteorological and air quality variables across global cities).

### Key Capabilities
- **Data Cleaning & Preprocessing:** Drops redundant imperial-unit columns, standardizes timestamps, imputes missing values using country-level medians (falling back to global medians), and clips extreme wind sensor outliers via IQR.
- **Exploratory Data Analysis (EDA):** Visualizes global temperature distributions, daily mean temperature trends, top 10 warmest countries, and temperature-vs-humidity relationships (`eda_weather_overview.png`).
- **Leakage-Free Time-Series Forecasting:** Engineers shifted per-city lag features (`temp_lag_1`, `temp_lag_2`, `temp_lag_3`) and a 7-step rolling average (`temp_rolling_7`), evaluating **Ridge Regression**, **Random Forest**, **Gradient Boosting**, and a **50/50 RF + GBR Ensemble** on a strict chronological 80/20 train-test split using MAE, RMSE, and R².
- **Feature Importance & Spatial Analysis:** Validates physical predictors via Random Forest feature importances and maps coordinate-level temperature gradients across latitude and longitude (`feature_importance_and_spatial.png`).
- **Multivariate Anomaly Detection:** Applies scaled **Isolation Forest** (`contamination=0.02`) across temperature, humidity, wind speed, and barometric pressure to flag extreme weather events (`anomaly_detection.png`).
- **Environmental & Air Quality Correlation:** Evaluates correlations between meteorological variables and air pollutants (`PM2.5`, `PM10`, `Ozone`, `CO`, `NO2`, `SO2`) via heatmap analysis (`air_quality_correlation.png`).

---

## Repository Structure
```text
pma-weather-forecasting/
├── weather_trend_forecasting.ipynb   # Complete executed notebook with outputs & charts
├── eda_weather_overview.png          # Saved EDA 4-panel visualization
├── feature_importance_and_spatial.png# Feature importance & spatial map
├── anomaly_detection.png             # Isolation Forest anomaly plot
├── air_quality_correlation.png       # Weather vs. air quality heatmap
|__ pre_forecast_eda_dashboard.png
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

---

## How to Run Locally

1. **Download the Dataset:**  
   Download `GlobalWeatherRepository.csv` (all 41 columns) from the [Global Weather Repository on Kaggle](https://kaggle.com "Global Weather Repository on Kaggle") and place it in the project root folder.

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv .venv
   
   .venv\Scripts\Activate

   pip install -r requirements.txt
   ```

3. **Launch Jupyter & Run the Notebook:**
   ```bash
   jupyter notebook weather_trend_forecasting.ipynb
   ```

---

## Key Takeaways 
- **Non-Linear Tree Ensembles Win:** Random Forest, Gradient Boosting, and their 50/50 ensemble outperform the linear Ridge baseline by capturing non-linear interactions between historical temperature lags, humidity, and geographic latitude.
- **Geographic Signal Matters:** Latitude strongly drives baseline thermal differences across global stations, validating spatial coordinates as essential features.
- **Multivariate Extremes & Dispersion:** Isolation Forest cleanly isolates sudden heatwaves and sharp pressure drops, while correlation analysis confirms that higher wind speeds disperse particulate matter (`PM2.5` and `PM10`).


## Key Takeaways (Insights)

- **Non-Linear Tree Ensembles Win (R² ≈ 0.92, MAE ≈ 1.35°C):** Random Forest (R² = 0.9175, MAE = 1.351°C) and Gradient Boosting (R² = 0.9205, MAE = 1.356°C) outperform the linear Ridge baseline (R² = 0.9049, MAE = 1.500°C). The 50/50 RF + GBR ensemble captures non-linear interactions between engineered lag features (`temp_lag_1–3`), 7-day rolling averages, humidity, and geography.
- **Time Is the Strongest Predictor:** Lag and rolling-average features dominate feature importance, confirming weather is strongly autocorrelated; the dataset also shows a clean diurnal cycle (minimum near 06:00, peak near 15:00) and seasonal cycle (Northern Hemisphere-weighted peak in July, ~25°C, vs. January, ~14°C).
- **Geographic Signal Matters:** Latitude strongly drives baseline thermal differences across global stations—temperatures cluster highest near the Equator (0°) and disperse widely at high latitudes (±40° to 60°), validating spatial coordinates as essential features.
- **Precipitation Is Zero-Inflated:** Over 50% of station-days record `0.0 mm` precipitation (median = 0.0, 75th percentile = 0.02 mm, max ≈ 74.52 mm), so forecasting rain requires classification (rain vs. no-rain) or conditional modeling rather than raw mean regression.
- **Multivariate Extremes & Dispersion:** Isolation Forest cleanly isolates extreme heatwaves and pressure drops, while correlation analysis confirms higher wind speeds disperse particulate matter (`PM2.5` and `PM10`).
- **Data Quality Matters:** Cleaning API sentinel values (e.g., `-999` in air-quality columns) and physically impossible readings (wind up to `2963 kph`, pressure up to `3006 mb`) before country-median imputation prevented severe model distortion.