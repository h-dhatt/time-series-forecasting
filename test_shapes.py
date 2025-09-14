import pandas as pd
from pathlib import Path

def test_feature_file_exists():
    root = Path(__file__).resolve().parents[1]
    f = root / 'data' / 'energy_load_features.csv'
    assert f.exists(), 'Run featurize.py first to create features.'
