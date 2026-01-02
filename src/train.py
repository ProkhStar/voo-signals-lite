#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from src.features import make_features
from src.backtest import run_backtest

def run(ticker="VOO"):
    path = Path("data/raw") / f"{ticker}.csv"
    if not path.exists():
        raise SystemExit("Corre primeiro download_data.py")

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = make_features(df, horizon=5)

    features = ['ret_1d','ret_5d','sma_diff','vol_10','rsi_14','atr_14','mom_10','mom_20']
    X = df[features]
    y = (df['target'] > 0).astype(int)

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    df_test = df.iloc[split:].copy()

    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1, verbosity=0, eval_metric='logloss')
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)

    df_bt, metrics = run_backtest(df_test, proba, threshold=0.6, cost_per_trade=0.001)

    print("===== RESULTADOS =====")
    print("AUC (5d horizon):", round(auc, 4))
    print("Sharpe (estratégia):", round(metrics['sharpe'], 2))
    print("Retorno total estratégia:", round(metrics['ret_strategy'], 4))
    print("Retorno buy & hold:", round(metrics['ret_buy_hold'], 4))
    print("Max drawdown:", round(metrics['max_drawdown'], 4))
    print("% dias LONG:", round(metrics['pct_long'], 4))
    print("Turnover:", round(metrics['turnover'], 4))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, Path("models")/f"{ticker}_xgb_5d.joblib")
    # opcionalmente exportar df_bt para csv
    df_bt.to_csv(f"results_{ticker}_test.csv")
    print(f"[OK] Backtest salvo em results_{ticker}_test.csv")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="VOO")
    args = p.parse_args()
    run(args.ticker)
