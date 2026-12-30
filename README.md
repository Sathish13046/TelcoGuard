# Customer Leaving Alert (TelcoGuard)

AI-powered customer retention and churn prediction dashboard built with Python 3.13,
Streamlit, Pandas, NumPy, Scikit-learn (Logistic Regression), Plotly and Joblib.
No database is used. The CSV file is the only data source.

## Important: check the Churn column first

`data/Customer_Churn_Cleaned.csv` is the dataset as supplied (converted from Excel).
Its Contract, tenure and MonthlyCharges values match IBM's public Telco Customer Churn
file, but **all 7,043 Churn labels are the opposite** of that file.

`data/Customer_Churn_Corrected.csv` is the same data with Yes and No swapped. To use it,
upload it in the sidebar and click **Save as project dataset**. Confirm with whoever
supplied the data which version is right.

## Install and run on Windows

1. Install Python 3.13 from https://www.python.org/downloads/windows/
2. Unzip the project, then open the `CustomerLeavingAlert` folder.
3. Click the address bar in File Explorer, type `cmd` and press Enter.
4. Run these commands one at a time:

```bat
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard opens at http://localhost:8501. Press Ctrl+C to stop it.
Next time, only the last command is needed.

## Data format

| Column | Accepted values |
|---|---|
| customerID | text |
| Contract | Month-to-month, One year, Two year |
| tenure | months, zero or more |
| MonthlyCharges | zero or more |
| Churn | Yes or No |

The app reads CSV only. In Excel use **File > Save As > CSV UTF-8**. Renaming an
`.xlsx` file to `.csv` does not convert it.

## File size

The upload box accepts up to 5 TB as configured, but the app holds the whole file in
memory and refuses files over 200 MB (`MAX_FILE_MB` in `app.py`; a 166 MB file needed about 3.7 GB of memory in testing). Larger data needs a
different, chunk-by-chunk processing design.

## Pages

Overview, Data Cleaning, Customer Analytics, Customer Prediction, Leaving Alerts and
Model Performance.

## How it works

* **Cleaning** (`preprocessing.py`): trims spaces, validates columns and values, reports
  every correction and removal. Rows with a repeated customerID keep the first record.
* **Model** (`model.py`): OneHotEncoder for Contract, StandardScaler for numbers and
  Logistic Regression in one Pipeline. 80:20 stratified split. Missing values are
  imputed inside the pipeline from training data only, which prevents leakage.
* **Retraining**: happens automatically when the data changes, or with **Retrain model**.
  At least 10 Yes and 10 No records are needed.
* **Risk bands**: High 70% and above, Medium 40% to below 70%, Low below 40%.
  The predicted status (May leave / Likely to stay) uses a 50% threshold.

## Limitations

* Results are **estimated churn likelihood**. The data has no dated monthly snapshots, so
  next-month predictions have not been independently validated.
* Only three inputs are used, so many reasons for leaving are invisible to the model.
* Scores for customers used in training are more favourable than for new customers.
* A `.joblib` file can run code when opened. Only use model files created by this app.

## Files

```
app.py              dashboard
preprocessing.py    data cleaning
model.py            training and prediction
requirements.txt
assets/style.css
.streamlit/config.toml   dark theme (keep this hidden folder)
models/churn_model.joblib
data/               your CSV, the corrected copy and a made-up sample
```
