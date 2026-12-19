"""Test setup: keep test runs out of the real database and the project folder."""
import os
import sys

# Set before app.api is imported, so it opens an in-memory database instead of data/pipeline.db.
os.environ["DB_PATH"] = ":memory:"
sys.dont_write_bytecode = True  # no __pycache__ folders from modules imported during tests
