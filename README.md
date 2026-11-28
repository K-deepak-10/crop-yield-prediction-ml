# CropYield — Crop Yield Prediction Studio

A friendly Streamlit web application based on `Crop_Yield_Base_Paper_Reviewed_Fixed.ipynb`.

For the Live Demo Website
https://crop-yield-prediction-ml-3nfatgnmneswocbkzsqind.streamlit.app/

## Features
- Sidebar navigation: Overview, Dataset Explorer, Model Lab, Predict Yield, About & Method
- CSV upload or local `data/yield_df.csv`
- Dataset tables with search, crop/year filters, selectable page size, page navigation, and CSV download
- Notebook-aligned cleaning: duplicate removal, India + six-crop subset, IQR outlier removal on yield and pesticide usage
- Model comparison for Linear Regression, KNN, and Gradient Boosting
- Optional five-fold GridSearchCV tuning for KNN and Gradient Boosting
- Test metrics (MAE/RMSE in t/ha and R²), actual-vs-predicted chart, residual analysis
- Interactive yield prediction and downloadable results
- Responsive Streamlit layout with Plotly charts

## Run locally (Windows)
1. Install Python 3.10–3.12 (recommended).
2. Extract this ZIP.
3. Open Command Prompt/PowerShell in the extracted `crop_yield_webapp` folder.
4. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
5. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Add your dataset as `data\yield_df.csv`, **or** upload the CSV in the app sidebar.
7. Start the website:
   ```powershell
   streamlit run app.py
   ```
8. Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Dataset requirements
The supplied notebook references `yield_df.csv`, but the notebook upload does not include the CSV itself. Upload the original CSV or put it in the `data` folder. Required columns:
- `Area`
- `Item`
- `Year`
- `hg/ha_yield`
- `average_rain_fall_mm_per_year`
- `pesticides_tonnes`
- `avg_temp`

The app follows the notebook's six selected crops and feature definitions. `Year` is kept for traceability but excluded from model inputs.

## Notes
- Model training is performed when you click the button in Model Lab. Optional tuning can take several minutes.
- Trained models are kept in the current Streamlit session. Refreshing the server or session may require retraining.
- Predictions are estimates from historical data, not guarantees. The random train-test split does not validate future-year forecasting.
