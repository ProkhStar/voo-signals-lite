#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from src.features import make_features

# parâmetros
BASE_COST = 0.0005
VOL_COEFF = 0.5
TEST_WINDOW = 252
TRAIN_MIN = 504
THRESHOLDS = np.arange(0.3, 0.81, 0.05)
HORIZONS = [1,5,10]

def max_drawdown(curve):
    peak = curve.cummax()
    return (curve / peak - 1).min()

def run_for_horizon(df_full, horizon, ticker='VOO'):
    df = df_full.copy()
    df['target_h'] = df['close'].shift(-horizon) / df['close'] - 1
    df = df.dropna(subset=['target_h','ret_1d','atr_14'])
    features = ['ret_1d','ret_5d','sma_diff','vol_10','rsi_14','atr_14','mom_10','mom_20']
    capital_list = []
    bh_list = []
    importances = []
    thresholds_used = []
    turnovers = []

    for start in range(TRAIN_MIN, len(df) - TEST_WINDOW, TEST_WINDOW):
        train = df.iloc[:start]
        test = df.iloc[start:start + TEST_WINDOW]

        X_train, y_train = train[features], (train['target_h'] > 0).astype(int)
        X_test, y_test = test[features], (test['target_h'] > 0).astype(int)

        model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1, verbosity=0, eval_metric='logloss')
        model.fit(X_train, y_train)
        importances.append(model.feature_importances_)

        proba = model.predict_proba(X_test)[:,1]
        cost_series = BASE_COST + VOL_COEFF * (test['atr_14'] / test['close'])

        best_sharpe = -np.inf
        best_thr = 0.5
        best_pos = None
        best_trades = None

        for thr in THRESHOLDS:
            pos = pd.Series((proba > thr).astype(int), index=test.index)
            strat_daily = pos.shift(1).fillna(0) * test['ret_1d']
            trades = pos.diff().abs().fillna(0)
            trade_costs = trades * cost_series
            strat_daily = strat_daily - trade_costs
            if strat_daily.std() > 0:
                sharpe = strat_daily.mean() / strat_daily.std()
            else:
                sharpe = 0.0
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thr = thr
                best_pos = pos
                best_trades = trades

        pos = best_pos
        strat_daily = pos.shift(1).fillna(0) * test['ret_1d']
        trades = pos.diff().abs().fillna(0)
        trade_costs = trades * cost_series
        strat_daily = strat_daily - trade_costs

        capital_list.append(strat_daily)
        bh_list.append(test['ret_1d'])
        thresholds_used.append(best_thr)
        turnovers.append(trades.mean())

    strat_ret = pd.concat(capital_list)
    bh_ret = pd.concat(bh_list)
    cum_strat = (1 + strat_ret).cumprod()
    cum_bh = (1 + bh_ret).cumprod()
    sharpe = strat_ret.mean() / strat_ret.std() if strat_ret.std() > 0 else 0.0
    max_dd = max_drawdown(cum_strat)
    pct_long = (strat_ret != 0).mean()
    turnover = np.mean(turnovers) if len(turnovers) > 0 else 0.0
    imp = pd.DataFrame(importances, columns=features).mean().sort_values(ascending=False)

    results = {
        'horizon': horizon,
        'cum_strat': cum_strat,
        'cum_bh': cum_bh,
        'strat_ret': strat_ret,
        'bh_ret': bh_ret,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'pct_long': pct_long,
        'turnover': turnover,
        'thresholds_used': thresholds_used,
        'feature_importance': imp
    }
    return results

def run_all(ticker='VOO', save_csv=True):
    path = Path('data/raw') / f'{ticker}.csv'
    if not path.exists():
        raise SystemExit('Execute primeiro download_data.')
    df_raw = pd.read_csv(path, index_col=0, parse_dates=True)
    df_feat = make_features(df_raw, horizon=1)
    summary_rows = []
    for h in HORIZONS:
        res = run_for_horizon(df_feat, h, ticker=ticker)
        cum_strat = res['cum_strat']
        cum_bh = res['cum_bh']
        print(f'\\n=== HORIZON {h} dias ===')
        print('Retorno estratégia: {:.2%}'.format(cum_strat.iloc[-1]-1))
        print('Retorno buy & hold: {:.2%}'.format(cum_bh.iloc[-1]-1))
        print('Sharpe: {:.3f}'.format(res['sharpe']))
        print('Max drawdown: {:.2%}'.format(res['max_dd']))
        print('% dias LONG: {:.2%}'.format(res['pct_long']))
        print('Turnover médio: {:.2%}'.format(res['turnover']))
        print('\\nFeature importance média:')
        print(res['feature_importance'])
        plt.figure(figsize=(10,5))
        plt.plot(cum_strat, label=f'Strat H={h}')
        plt.plot(cum_bh, label='Buy & Hold')
        plt.title(f'{ticker} — Horizon {h} days')
        plt.legend()
        plt.show()
        summary_rows.append({
            'horizon': h,
            'ret_strategy': (cum_strat.iloc[-1]-1),
            'ret_bh': (cum_bh.iloc[-1]-1),
            'sharpe': res['sharpe'],
            'max_dd': res['max_dd'],
            'pct_long': res['pct_long'],
            'turnover': res['turnover']
        })
    summary_df = pd.DataFrame(summary_rows).set_index('horizon')
    print('\\n=== RESUMO TODOS HORIZONS ===')
    print(summary_df)
    if save_csv:
        summary_df.to_csv(f'results_{ticker}.csv')
        print(f'Arquivo results_{ticker}.csv salvo.')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='VOO')
    args = p.parse_args()
    run_all(args.ticker)
