# src/config.py

import os
from pathlib import Path
import joblib

def project_root() -> Path:
    """プロジェクトのルートディレクトリを返す"""
    return Path(__file__).resolve().parents[1]

def load_hillstrom():
    data_path = project_root() / "data" / "hillstrom_visit.pkl"
    return joblib.load(data_path)

def load_hillstrom_refix():
    data_path = project_root() / "data" / "hillstrom_visit_womens_meil.pkl"
    return joblib.load(data_path)
