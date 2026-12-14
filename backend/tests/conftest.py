"""Shared pytest setup: make the backend package importable from tests."""
from __future__ import annotations

import os
import sys

# Tests must never hit a live LLM endpoint. Set this BEFORE any test module
# imports the app: config binds environment variables at import time, and
# load_dotenv(override=False) will not clobber an existing value.
os.environ["LLM_MODE"] = "mock"

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
