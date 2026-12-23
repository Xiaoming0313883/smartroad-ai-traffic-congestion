"""Launcher that reads dashboard/.env and starts Streamlit with configured host & port."""
import subprocess
import sys
from pathlib import Path
from config import load_settings

if __name__ == "__main__":
    cfg = load_settings()
    app_file = Path(__file__).resolve().parent / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_file),
        "--server.port", str(cfg.port),
        "--server.address", cfg.host,
        "--server.headless", "true" if cfg.headless else "false",
        "--browser.gatherUsageStats", "false",
    ]
    print(f"Starting {cfg.app_title} on http://{cfg.host}:{cfg.port} (default model: {cfg.default_model_name})")
    sys.exit(subprocess.call(cmd, cwd=str(app_file.parent)))
