# VANET Traffic Congestion Classification System (SAIA 2113)

End-to-end Machine Learning classification pipeline and classic light **Streamlit** dashboard predicting 4-class road congestion (`Free-flow`, `Moderate`, `Heavy`, `Gridlock`) from **6 sensor inputs** (3 Road Traffic + 3 VANET Wireless Network) using the single best model (**Random Forest**, `n_estimators=50`, `max_depth=5`).

## Project Structure
- `ML_VANET_Traffic_Project.ipynb` — Complete EDA, preprocessing (`avg_wait_time_s` clipped `>= 0`, stratified `70/15/15` split), 3-model tuning (*Logistic Regression, Decision Tree, Random Forest*), Broken Sensor Robustness validation test, independent test evaluation, and error analysis.
- `dashboard/` — Standalone classic light Streamlit application (`dashboard/app.py`), interactive top-down Road & VANET RSU scene (`dashboard/traffic_scene.py`), `.env` configuration (`dashboard/.env.example`), and launcher (`dashboard/run.py`).
- `models/` — Exported single production model (`model.joblib`, `101 KB`) and 6-feature schema (`feature_schema.json`).
- `data/demo_samples.csv` — 20 unseen held-out Test-set observations for live verification.
- `reports/` — Live CSV results (`validation_comparison.csv`, `test_results.csv`, `broken_sensor_results.csv`, `ablation_results.csv`, `train_class_means.csv`, `error_analysis_means.csv`, `error_summary.csv`) and notebook figures (`fig1_classes.png` – `fig5_confusion_matrix.png`).

## Dataset Source
- **VANET Traffic Congestion Dataset** (Kaggle / UCI Machine Learning):  
  https://www.kaggle.com/datasets/ucimachinelearning/vanet-traffic-congestion-dataset  
  Place `vanet_traffic_data.csv` in the project root if re-running `ML_VANET_Traffic_Project.ipynb`.

## Local Quick Start
```bash
pip install -r requirements.txt
cp dashboard/.env.example dashboard/.env
python dashboard/run.py
```

## Streamlit Community Cloud Deployment
- **Main file path:** `dashboard/app.py`
- **Python version:** `3.13` (`runtime.txt`)
