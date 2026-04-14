# Soybean Futures Price Forecasting & Procurement Decision System

## 📈 Project Overview

This project provides an end-to-end solution for forecasting futures prices and generating actionable procurement recommendations. It leverages time series analysis (ARIMA), rolling grid search for model tuning, and automated report generation to support data-driven procurement decisions.

### Key Features

- **Automated Data Fetching:** Uses AKShare to retrieve up-to-date futures data.
- **Exploratory Data Analysis (EDA):** Jupyter notebook for data cleaning, visualization, and stationarity testing as illustration
- **Model Selection & Training:** Nested grid search to optimize ARIMA parameters and training window using rolling validation.
- **Forecasting:** Produces 5-day price forecasts with variance/confidence intervals.
- **Procurement Report Generation:** Generates detailed markdown and Excel reports with market overview, forecast, risk analysis, and procurement recommendations.
- **Reproducible Environment:** All dependencies managed via `environment.yml` (Conda + pip).

---

## 🗂️ Project Structure

- `main.py` — Main entry point: runs data loading, model selection, training, forecasting, and report generation.
- `report_gen.py` — Contains the `ProcurementReportGenerator` class for creating procurement reports.
- `EDA.ipynb` — An illustration for exploratory data analysis and model validation.
- `models/` — Stores model configuration (`RB0_config.json`) and trained model objects (`RB0_model.pkl`).
- `reports/` — Contains generated procurement reports in markdown and Excel formats.
- `environment.yml` — Conda environment specification for reproducibility.

---

## 🚀 How to Use

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate futures_analysis
```

### 2. Exploratory Data Analysis (Optional)

Open `EDA.ipynb` in Jupyter Notebook to explore the data, visualize trends, and validate model performance.

### 3. Run the Main Application

```bash
python main.py
```

- This script will:
  - Fetch the latest soybean futures data.
  - Perform model selection and training.
  - Generate a 5-day price forecast.
  - Create a market forecasting report in the `reports/` folder.

### 4. Review Reports

- Markdown and Excel reports are generated in the `reports/` directory.
- Reports include:
  - Market overview and trend analysis.
  - 5-day forecast with variance and confidence intervals.
  - Procurement recommendations and risk notes.
  - Model configuration details.

---

## 📦 Dependencies

- Python 3.11
- numpy, pandas, scipy, statsmodels, matplotlib, seaborn
- akshare (for financial data)
- openpyxl, xlrd (for Excel report export)
- jupyter, notebook

All dependencies are listed in `environment.yml`.

---

## 📝 Example Report Output

- Market overview with current price, moving averages, and volatility.
- 5-day forecast table with variance and confidence intervals.
- Procurement recommendation (e.g., maintain, increase, or delay orders) based on forecast and risk analysis.

---

## 🛡️ License

This project is licensed under the MIT License. You are free to use, modify, and distribute this software with attribution. See the LICENSE file for details.

---
