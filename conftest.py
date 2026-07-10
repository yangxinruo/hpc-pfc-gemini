"""Fallback so tests can `from src.task import ...` even without the editable install.

Normally `pip install -e .` (see README) puts the repo root on the path for
everything -- scripts, notebooks, tests alike. This empty conftest.py is a belt:
its mere presence makes pytest prepend the repo root to sys.path, so `pytest`
keeps working right after a fresh `.venv` is created, before `-e .` is rerun.
"""
