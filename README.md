# TARDIS

SNCF train delay analysis and prediction.

## Files

| File | Description |
|------|-------------|
| `dataset.csv` | Raw input data |
| `tardis_eda.ipynb` | Data cleaning, EDA and feature engineering |
| `cleaned_dataset.csv` | Output of the EDA notebook |
| `tardis_model.ipynb` | Model training, evaluation and selection |
| `model.joblib` | Trained Random Forest model |
| `encoders.joblib` | Label encoders for categorical features |
| `features.joblib` | Feature list in the correct order |
| `tardis_dashboard.py` | Streamlit dashboard |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

Run the notebooks in order:

```bash
jupyter notebook tardis_eda.ipynb
jupyter notebook tardis_model.ipynb
```

Then launch the dashboard:

```bash
streamlit run tardis_dashboard.py
```

## Dashboard

The dashboard has four sections:

- Summary KPIs: average delay, punctuality rate, cancellation rate
- Delay distribution histogram and delay over time line chart
- Station comparison and delay causes breakdown
- Correlation heatmap
- Prediction interface: enter journey parameters and get a predicted delay in minutes

All charts update when you change the filters in the sidebar.

## Model

A Random Forest Regressor trained on 80% of the data and evaluated on the remaining 20%.
Input features include route info, temporal features and delay cause percentages.
The model significantly outperforms the mean-delay baseline on RMSE, MAE and R2.
