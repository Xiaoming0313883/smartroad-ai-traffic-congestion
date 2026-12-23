# SmartRoad AI — Traffic Congestion Dashboard (SAIA 2113)

Interactive Streamlit web application for real-time 4-class road traffic congestion inference (`Free-flow`, `Moderate`, `Heavy`, `Gridlock`) using the 13 roadside traffic, control, and weather features trained in `../VANET_Traffic_Congestion_ML_Pipeline.ipynb`.

## Configuration (`.env`)
Edit `dashboard/.env` (or copy `.env.example` to `.env`) to customize:
- `STREAMLIT_SERVER_PORT` (default `8501`)
- `STREAMLIT_SERVER_ADDRESS` (default `127.0.0.1`)
- `DEFAULT_MODEL_NAME` (`best`, `Logistic Regression`, `Random Forest`, `Decision Tree`, `Gaussian Naive Bayes`, or `k-NN`)
- `ALLOW_MODEL_SWITCHING` (`true` / `false`)
- `CONFIDENCE_WARN_THRESHOLD` (`0.70`)

## Installation & Execution
```powershell
cd dashboard
pip install -r requirements.txt
python run.py
```
*(Or directly with Streamlit: `streamlit run app.py`)*
