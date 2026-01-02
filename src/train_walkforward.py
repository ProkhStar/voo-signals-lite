import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from src.features import make_features

COST_PER_TRADE = 0.001   # 0.10%
TEST_WINDOW = 252         # ~1 ano
TRAIN_MIN = 504           # ~2 anos
THRESHOLD_GRID = np.arange(0.5, 0.81, 0.05)

def max_drawdown(curve):
    peak = curve.cummax()
    return (curve / peak - 1).min()

def run(ticker='VOO'):
    df = pd.read_csv(f'data/raw/{ticker}.csv', index_col=0, parse_dates=True)
    df = make_features(df, horizon=1)

    features = ['ret_1d','ret_5d','sma_diff','vol_10','rsi_14','atr_14','mom_10','mom_20']
    capital = []
    importances = []

    for start in range(TRAIN_MIN, len(df)-TEST_WINDOW, TEST_WINDOW):
        train = df.iloc[:start]
        test = df.iloc[start:start+TEST_WINDOW]

        X_train, y_train = train[features], (train['target']>0).astype(int)
        X_test, y_test = test[features], (test['target']>0).astype(int)

        model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, eval_metric='logloss')
        model.fit(X_train, y_train)
        importances.append(model.feature_importances_)

        proba = model.predict_proba(X_test)[:,1]

        # otimizar threshold
        best_sharpe = -np.inf
        best_thr = 0.5
        for thr in THRESHOLD_GRID:
            pos = pd.Series((proba>thr).astype(int), index=test.index)
            ret = pos*test['target']
            trades = pos.diff().abs().fillna(0)
            ret -= trades*COST_PER_TRADE
            if ret.std()>0:
                sharpe = ret.mean()/ret.std()
                if sharpe>best_sharpe:
                    best_sharpe = sharpe
                    best_thr = thr

        pos = pd.Series((proba>best_thr).astype(int), index=test.index)
        ret = pos*test['target']
        trades = pos.diff().abs().fillna(0)
        ret -= trades*COST_PER_TRADE

        capital.append(ret)

    strat_ret = pd.concat(capital)
    bh_ret = df.loc[strat_ret.index,'target']

    cum_strat = (1+strat_ret).cumprod()
    cum_bh = (1+bh_ret).cumprod()

    print(f'Threshold ótimo: {best_thr:.2f} (max Sharpe {best_sharpe:.2f})')
    print('===== WALK-FORWARD FINAL =====')
    print(f'Retorno estratégia: {(cum_strat.iloc[-1]-1)*100:.2f}%')
    print(f'Retorno buy & hold: {(cum_bh.iloc[-1]-1)*100:.2f}%')
    print(f'Sharpe: {strat_ret.mean()/strat_ret.std():.2f}')
    print(f'Max drawdown: {max_drawdown(cum_strat)*100:.2f}%')
    print(f'% dias LONG: {(strat_ret!=0).mean()*100:.2f}%')
    print(f'Turnover médio: {pos.diff().abs().mean()*100:.2f}%')

    # feature importance média
    imp = pd.DataFrame(importances, columns=features).mean().sort_values(ascending=False)
    print('\nFeature importance média:')
    print(imp)

    plt.figure(figsize=(10,5))
    plt.plot(cum_strat, label='Strategy (WF)')
    plt.plot(cum_bh, label='Buy & Hold')
    plt.legend()
    plt.title(f'{ticker} – Walk-forward Equity Curve')
    plt.show()

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='VOO')
    args = p.parse_args()
    run(args.ticker)
