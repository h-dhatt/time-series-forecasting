import pandas as pd
import numpy as np
from pathlib import Path

def make_features(df, lags=(1,2,7), rollings=(7,30)):
    df = df.copy()
    df['dow'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    for L in lags:
        df[f'load_lag{L}'] = df['load'].shift(L)
        df[f'temp_lag{L}'] = df['temp'].shift(L)
    for w in rollings:
        df[f'load_roll{w}'] = df['load'].shift(1).rolling(w).mean()
        df[f'temp_roll{w}'] = df['temp'].shift(1).rolling(w).mean()
    df = df.dropna().reset_index(drop=True)
    return df

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    data_path = root / 'data' / 'energy_load.csv'
    df = pd.read_csv(data_path, parse_dates=['date'])
    feat = make_features(df)
    out = root / 'data' / 'energy_load_features.csv'
    feat.to_csv(out, index=False)
    print(f'Wrote {out}, shape={feat.shape}')