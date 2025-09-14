import pandas as pd, numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

def time_split(df, split_date):
    train = df[df['date'] < split_date]
    test = df[df['date'] >= split_date]
    return train, test

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    feat_path = root / 'data' / 'energy_load_features.csv'
    df = pd.read_csv(feat_path, parse_dates=['date'])
    split_date = df['date'].iloc[int(0.8*len(df))]
    train, test = time_split(df, split_date)

    X_cols = [c for c in df.columns if c not in ['date','load']]
    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=0,
        n_jobs=-1
    )
    rf.fit(train[X_cols], train['load'])
    pred = rf.predict(test[X_cols])

    mae = mean_absolute_error(test['load'], pred)
    rmse = mean_squared_error(test['load'], pred, squared=False)
    mape = (np.abs((test['load']-pred)/test['load']).mean())*100

    outdir = root / 'outputs'
    outdir.mkdir(exist_ok=True)
    with open(outdir/'tuned_metrics.txt','w') as f:
        f.write(f'MAE={mae:.3f}\nRMSE={rmse:.3f}\nMAPE%={mape:.2f}\n')

    plt.figure()
    plt.plot(test['date'], test['load'], label='Actual')
    plt.plot(test['date'], pred, label='Predicted')
    plt.title('Tuned Random Forest')
    plt.xlabel('Date'); plt.ylabel('Load'); plt.legend()
    plt.tight_layout()
    plt.savefig(outdir/'tuned_plot.png', dpi=150)
    print(f'Metrics saved to {outdir}/tuned_metrics.txt, plot saved.')