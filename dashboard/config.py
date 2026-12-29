import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

DASHBOARD_DIR = Path(__file__).resolve().parent
ENV_PATH = DASHBOARD_DIR / ".env"


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (DASHBOARD_DIR / p).resolve()


def _as_bool(val: str, default: bool = True) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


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


@dataclass(frozen=True)
class AppSettings:
    app_title: str
    app_subtitle: str
    port: int
    host: str
    headless: bool
    confidence_warn_threshold: float
    model_path: Path
    schema_path: Path
    reports_dir: Path
    demo_samples_path: Path
    env_file_path: Path


def load_settings() -> AppSettings:
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    return AppSettings(
        app_title=_get_setting("APP_TITLE", "VANET Traffic Congestion Classification System"),
        app_subtitle=_get_setting("APP_SUBTITLE", "Road Traffic & V2X Wireless Network Analysis Dashboard (SAIA 2113)"),
        port=int(_get_setting("STREAMLIT_SERVER_PORT", "8501")),
        host=_get_setting("STREAMLIT_SERVER_ADDRESS", "127.0.0.1"),
        headless=_as_bool(_get_setting("STREAMLIT_SERVER_HEADLESS", "true"), True),
        confidence_warn_threshold=float(_get_setting("CONFIDENCE_WARN_THRESHOLD", "0.80")),
        model_path=_resolve_path(_get_setting("MODEL_PATH", "../models/model.joblib")),
        schema_path=_resolve_path(_get_setting("SCHEMA_PATH", "../models/feature_schema.json")),
        reports_dir=_resolve_path(_get_setting("REPORTS_DIR", "../reports")),
        demo_samples_path=_resolve_path(_get_setting("DEMO_SAMPLES_PATH", "../data/demo_samples.csv")),
        env_file_path=ENV_PATH if ENV_PATH.exists() else (DASHBOARD_DIR / ".env.example"),
    )
