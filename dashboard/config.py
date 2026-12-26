import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

DASHBOARD_DIR = Path(__file__).resolve().parent
ENV_PATH = DASHBOARD_DIR / ".env"
load_dotenv(ENV_PATH, override=True)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (DASHBOARD_DIR / p).resolve()


def _as_bool(val: str, default: bool = True) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


MODEL_FILE_MAP = {
    "best": "best_model.joblib",
    "Logistic Regression": "logreg_pipeline.joblib",
    "Random Forest": "random_forest_pipeline.joblib",
    "Decision Tree": "decision_tree_pipeline.joblib",
    "Gaussian Naive Bayes": "gaussian_nb_pipeline.joblib",
    "k-NN": "knn_pipeline.joblib",
}


@dataclass(frozen=True)
class AppSettings:
    app_title: str
    app_subtitle: str
    port: int
    host: str
    headless: bool
    default_model_name: str
    allow_model_switching: bool
    confidence_warn_threshold: float
    max_batch_rows: int
    models_dir: Path
    schema_path: Path
    reports_dir: Path
    demo_samples_path: Path
    env_file_path: Path


def _get_setting(key: str, default: str) -> str:
    val = os.getenv(key)
    if val is not None and val != "":
        return str(val)
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def load_settings() -> AppSettings:
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    return AppSettings(
        app_title=_get_setting("APP_TITLE", "Road Traffic Congestion Classification System"),
        app_subtitle=_get_setting("APP_SUBTITLE", "Roadside Traffic, Intersection Control & Weather Analysis Dashboard (SAIA 2113)"),
        port=int(_get_setting("STREAMLIT_SERVER_PORT", "8501")),
        host=_get_setting("STREAMLIT_SERVER_ADDRESS", "127.0.0.1"),
        headless=_as_bool(_get_setting("STREAMLIT_SERVER_HEADLESS", "true"), True),
        default_model_name=_get_setting("DEFAULT_MODEL_NAME", "Logistic Regression"),
        allow_model_switching=_as_bool(_get_setting("ALLOW_MODEL_SWITCHING", "true"), True),
        confidence_warn_threshold=float(_get_setting("CONFIDENCE_WARN_THRESHOLD", "0.70")),
        max_batch_rows=int(_get_setting("MAX_BATCH_ROWS", "50000")),
        models_dir=_resolve_path(_get_setting("MODELS_DIR", "../models")),
        schema_path=_resolve_path(_get_setting("SCHEMA_PATH", "../models/feature_schema.json")),
        reports_dir=_resolve_path(_get_setting("REPORTS_DIR", "../reports")),
        demo_samples_path=_resolve_path(_get_setting("DEMO_SAMPLES_PATH", "../data/demo_samples.csv")),
        env_file_path=ENV_PATH if ENV_PATH.exists() else (DASHBOARD_DIR / ".env.example"),
    )
