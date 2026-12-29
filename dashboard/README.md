# VANET Traffic Congestion Dashboard (SAIA 2113)

Classic light Streamlit web application powered by the single best model (**Random Forest**, `n_estimators=50`, `max_depth=5`) trained in `../ML_VANET_Traffic_Project.ipynb`, predicting 4-class road congestion (`Free-flow`, `Moderate`, `Heavy`, `Gridlock`) from **6 sensor inputs** (3 Road Traffic + 3 VANET Wireless Network).

## Configuration (`.env`)
Edit `dashboard/.env` (or copy `.env.example` to `.env`):
- `STREAMLIT_SERVER_PORT` (default `8501`)
- `STREAMLIT_SERVER_ADDRESS` (default `127.0.0.1`)
- `MODEL_PATH` (`../models/model.joblib`)
- `CONFIDENCE_WARN_THRESHOLD` (`0.80`)

## Run Locally
```powershell
cd dashboard
pip install -r requirements.txt
python run.py
```
