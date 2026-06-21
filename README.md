# ASTraM AI Traffic Intelligence Platform

Startup-grade Streamlit dashboard for forecasting event-related traffic congestion and recommending traffic police deployment, barricading, and diversion plans.

## What It Includes

- Dataset inspection with column names, data types, missing values, categorical uniques, and summary statistics.
- Automatic congestion target detection. If no explicit congestion column exists, the app derives a severity label from road closure, priority, event cause, status, and event duration.
- Feature engineering for event hour, weekday, month, weekend flag, peak hour flag, event duration bucket, crowd size bucket, location history, spatial span, and density proxies.
- Model training with Random Forest, Gradient Boosting, Logistic Regression, and optional XGBoost.
- Model comparison, feature importance, holdout predictions, and persisted model artifact.
- Streamlit pages: Home, Predict Event Impact, Analytics, Traffic Heatmap, Historical Events, and Post Event Learning.
- Folium marker-cluster map, Plotly dashboards, dark-mode command-center UI, and operational recommendation engine.

## Project Structure

```text
app.py
train_model.py
requirements.txt
data/
  Astram event data_anonymized.csv
  post_event_feedback.csv
models/
  congestion_model.pkl
  model_comparison.csv
  feature_importance.csv
utils/
  data_processing.py
  recommendations.py
  visualization.py
assets/
```

## Run

```powershell
python -m pip install -r requirements.txt
python train_model.py --data "data\Astram event data_anonymized.csv" --model-dir models --n-iter 4
python -m streamlit run app.py
```

The app also auto-trains a compact model if `models/congestion_model.pkl` is missing.

## Current Verified Model

The current run selected Gradient Boosting as the best model.

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Gradient Boosting | 0.8826 | 0.8822 | 0.9801 |
| Logistic Regression | 0.8648 | 0.8635 | 0.9773 |
| Random Forest | 0.8477 | 0.8453 | 0.9763 |

## Demo Flow

1. Open Home to show the problem, KPIs, recent events, and congestion overview.
2. Open Predict Event Impact and enter event type, location, crowd size, duration, date, time, and road closure status.
3. Show predicted risk, probability, delay, officers, barricades, diversions, and generated AI traffic plan.
4. Open Analytics for event, monthly, peak-hour, and location intelligence.
5. Open Traffic Heatmap for the command-center map.
6. Open Post Event Learning to compare predicted vs actual congestion and store feedback for retraining.

## Suggested Next Improvements

- Add live traffic speed, vehicle volume, weather, signal phase, and queue length feeds.
- Validate derived congestion labels with traffic police ground truth.
- Calibrate probabilities before using deployment thresholds operationally.
- Add geospatial features such as distance to arterial roads, junction class, venue clusters, and road capacity.
- Retrain on rolling windows and monitor drift by event type, zone, corridor, and time of day.
