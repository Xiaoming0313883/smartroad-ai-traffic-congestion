# SmartRoad AI — Traffic Congestion Intelligence

End-to-end Machine Learning classification pipeline and interactive **Streamlit** dashboard for predicting 4-class urban road traffic congestion (`Free-flow`, `Moderate`, `Heavy`, `Gridlock`) from 13 roadside traffic, vehicle control, and weather measurements.

## Project Structure
- `VANET_Traffic_Congestion_ML_Pipeline.ipynb` — End-to-end EDA, physical bound cleaning, leakage-free preprocessing (`70/15/15` stratified split), 5-model hyperparameter tuning (*Logistic Regression, Decision Tree, Random Forest, k-NN, Gaussian Naive Bayes*), independent test evaluation, and error analysis.
- `dashboard/` — Standalone Streamlit web application (`dashboard/app.py`) with `.env` configuration (`dashboard/.env.example`) and launcher (`dashboard/run.py`).
- `models/` — Exported `scikit-learn` inference pipelines (`*.joblib`) and `feature_schema.json`.
- `data/demo_samples.csv` — 20 held-out unseen Test-set observations (5 per congestion state) for live verification.
- `reports/` — Validation & Test metrics CSVs and diagnostic figures.

## Dataset Source
- **VANET Traffic Congestion Dataset** (Kaggle / UCI Machine Learning):  
  https://www.kaggle.com/datasets/ucimachinelearning/vanet-traffic-congestion-dataset  
  Place `vanet_traffic_data.csv` in the project root if re-running the training notebook.

## Local Quick Start
```bash
pip install -r requirements.txt
cp dashboard/.env.example dashboard/.env
python dashboard/run.py
```

## Streamlit Community Cloud Deployment
- **Main file path:** `dashboard/app.py`
- **Python version:** `3.13` (`runtime.txt`)
- *(Optional)* Add custom environment variables from `dashboard/.env.example` in **App Settings → Secrets**.
