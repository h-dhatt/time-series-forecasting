import numpy as np, pandas as pd
from pathlib import Path

def synth_series(n_days=800, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    # Trend + seasonality + weekly pattern + holiday noise
    trend = 0.005 * t
    yearly = 2.0 * np.sin(2*np.pi*t/365.0)
    weekly = 1.0 * np.sin(2*np.pi*t/7.0)
    noise = rng.normal(0, 0.5, size=n_days)
    load = 10 + trend + yearly + weekly + noise
    # add temperature (correlated feature) and a calendar
    temp = 20 + 10*np.sin(2*np.pi*(t+30)/365.0) + rng.normal(0,1.0,n_days)
    date = pd.date_range('2018-01-01', periods=n_days, freq='D')
    df = pd.DataFrame({'date': date, 'load': load, 'temp': temp})
    return df

if __name__ == '__main__':
    df = synth_series()
    out = Path(__file__).resolve().parents[1] / 'data' / 'energy_load.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'Wrote {out}')