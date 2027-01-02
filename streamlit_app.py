"""Root entrypoint for Streamlit Community Cloud and container deployments."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alphasense.app.frontend.app import render_app  # noqa: E402

render_app()
