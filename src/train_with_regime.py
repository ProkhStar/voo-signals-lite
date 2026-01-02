#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from src.features import make_features

BASE_COST = 0.0005
VOL_COEFF = 0.5
TEST_WINDOW = 252
TRAIN_MIN = 504
THRESHOLDS = np.arange(0.5, 0.81, 0.05)
VOL_SCALE = 1.0

def max_drawdown(curve):
    peak = curve.cummax()
    return (curve / peak - 1).min()

def run(ticker='VOO', horizon=5):
    path = Path('data/raw') / f'{ticker}.csv'
    if not path.exists():
        raise SystemExit('Faz primeiro download_data.')

    df_raw = pd.read_csv(path, index_col=0, parse_dates=True)
    df = make_features(df_raw, horizon=1)
    df['sma_50'] = df['close'].rolling(50).mean()
    df['sma_200'] = df['close'].rolling(200).mean()
    df['vol_60'] = df['ret_1d'].rolling(60).std()
    df['target_h'] = df['close'].shift(-horizon) / df['close'] - 1
    df = df.dropna(subset=['target_h','ret_1d','atr_14','vol_60','sma_50','sma_200'])

    features = ['ret_1d','ret_5d','sma_diff','vol_10','rsi_14','atr_14','mom_10','mom_20']
    capital = []
    bh_list = []
    importances = []
    thresholds_used = []
    thresholds_window = []

    for start in range(TRAIN_MIN, len(df) - TEST_WINDOW, TEST_WINDOW):
        train = df.iloc[:start]
        test = df.iloc[start:start+TEST_WINDOW]

        X_train, y_train = train[features], (train['target_h'] > 0).astype(int)
        X_test, y_test = test[features], (test['target_h'] > 0).astype(int)

        model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                  eval_metric='logloss', random_state=42, n_jobs=-1, verbosity=0)
        model.fit(X_train, y_train)
        importances.append(model.feature_importances_)

        proba = model.predict_proba(X_test)[:, 1]
        cost_series = BASE_COST + VOL_COEFF * (test['atr_14'] / test['close'])
        train_vol_median = train['vol_60'].median()

        best_sharpe = -np.inf
        best_thr = 0.5
        best_pos = None

        for thr in THRESHOLDS:
            pos = pd.Series((proba > thr).astype(int), index=test.index)
            risk_on = (test['sma_50'] > test['sma_200']) & (test['vol_60'] < train_vol_median * VOL_SCALE)
            pos_reg = pos.where(risk_on, 0).astype(int)

            strat_daily = pos_reg.shift(1).fillna(0) * test['ret_1d']
            trades = pos_reg.diff().abs().fillna(0)
            trade_costs = trades * cost_series
            strat_daily = strat_daily - trade_costs

            if strat_daily.std() > 0:
                sharpe = strat_daily.mean() / strat_daily.std()
            else:
                sharpe = 0.0

            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thr = thr
                best_pos = pos_reg

        pos_final = best_pos
        strat_daily = pos_final.shift(1).fillna(0) * test['ret_1d']
        trades = pos_final.diff().abs().fillna(0)
        trade_costs = trades * cost_series
        strat_daily = strat_daily - trade_costs

        capital.append(strat_daily)
        bh_list.append(test['ret_1d'])
        thresholds_used.append(best_thr)
        thresholds_window.append(best_sharpe)

    strat_ret = pd.concat(capital)
    bh_ret = pd.concat(bh_list)
    cum_strat = (1 + strat_ret).cumprod()
    cum_bh = (1 + bh_ret).cumprod()
    sharpe = strat_ret.mean() / strat_ret.std() if strat_ret.std() > 0 else 0.0
    max_dd = max_drawdown(cum_strat)
    pct_long = (strat_ret != 0).mean()
    turnover = ((strat_ret != 0).astype(int).diff().abs().fillna(0).mean())
    imp = pd.DataFrame(importances, columns=features).mean().sort_values(ascending=False)

    print(f'=== Regime Filter (horizon={horizon}) ===')
    print(f'Median thresholds Sharpe (windows): {np.mean(thresholds_window):.4f}')
    print(f'Thresholds usados (por janela): {thresholds_used}')
    print('===== RESULTADOS =====')
    print(f'Retorno estratégia: {(cum_strat.iloc[-1]-1)*100:.2f}%')
    print(f'Retorno buy & hold: {(cum_bh.iloc[-1]-1)*100:.2f}%')
    print(f'Sharpe: {sharpe:.3f}')
    print(f'Max drawdown: {max_dd*100:.2f}%')
    print(f'% dias LONG: {pct_long*100:.2f}%')
    print(f'Turnover médio: {turnover*100:.2f}%')
    print('\nFeature importance média:')
    print(imp)

    plt.figure(figsize=(12,6))
    plt.plot(cum_bh, label='Buy & Hold', alpha=0.6)
    plt.plot(cum_strat, label='Strategy (Regime Filter)', linewidth=2)
    plt.legend()
    plt.title(f'{ticker} — Strategy with Regime Filter (h={horizon})')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='VOO')
    p.add_argument('--horizon', type=int, default=5, help='Horizon to train (days)')
    args = p.parse_args()
    run(args.ticker, horizon=args.horizon)
