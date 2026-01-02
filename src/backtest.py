import numpy as np
import pandas as pd

def run_backtest(df, proba, threshold=0.6, cost_per_trade=0.001):
    """
    Backtest simples:
     - proba: array-like de probabilidades (mesmo index que df)
     - threshold: probabilidade mínima para estar LONG
     - cost_per_trade: custo fixo por trade (p.ex. 0.001 = 0.1%)
    Retorna df_test com curva e métricas.
    """
    df = df.copy()
    df['proba'] = proba
    df['signal'] = (df['proba'] > threshold).astype(int)
    # posição aplicada ao dia seguinte
    df['pos'] = df['signal'].shift(1).fillna(0).astype(int)
    # custos quando troca de posição
    df['trade'] = df['pos'].diff().abs().fillna(0)
    df['trade_cost'] = df['trade'] * cost_per_trade
    # usamos retorno diário real para PnL
    df['strategy_return'] = df['pos'] * df['ret_1d'] - df['trade_cost']
    df['cum_strategy'] = (1 + df['strategy_return']).cumprod()
    df['cum_buy_hold'] = (1 + df['ret_1d']).cumprod()

    sharpe = (np.sqrt(252) * df['strategy_return'].mean() / df['strategy_return'].std()) if df['strategy_return'].std() != 0 else 0.0

    metrics = {
        'sharpe': sharpe,
        'ret_strategy': df['cum_strategy'].iloc[-1] - 1,
        'ret_buy_hold': df['cum_buy_hold'].iloc[-1] - 1,
        'max_drawdown': ((df['cum_strategy'] / df['cum_strategy'].cummax()) - 1).min(),
        'pct_long': df['pos'].mean(),
        'turnover': df['trade'].mean()
    }
    return df, metrics
