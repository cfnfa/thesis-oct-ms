"""Project-wide configuration for PRECEM.

The dataset location is configurable through the ``PRECEM_DATA_PATH``
environment variable. For local development, create a ``.env`` file in the
repository root (see ``.env.example``) and point it to the directory that
contains the project datasets.

If no value is supplied, the default is ``<repository root>/data``.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# This file lives in the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent

# Load the repository-level .env before defining paths. 
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _resolve_data_path() -> Path:
    """Return the configured dataset directory as an absolute Path..
    """
    configured_path = os.getenv("PRECEM_DATA_PATH", "data").strip()
    if not configured_path:
        configured_path = "data"

    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


# Keep the historical variable name used by the project pipelines.
# A string is exposed for compatibility with code that uses os.path.join().
DATASET_PATH = _resolve_data_path()
dataset_path = str(DATASET_PATH)
