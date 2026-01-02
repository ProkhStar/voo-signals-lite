import pandas as pd
import numpy as np

def make_features(df, horizon=1):
    """
    Calcula features técnicas e target.
    horizon: dias à frente para o target (usado apenas para treino/label)
    Retorna df com colunas: close, ret_1d, ret_5d, sma_diff, vol_10, rsi_14, atr_14, mom_10, mom_20, target
    """
    df = df.copy()
    # garantir colunas numéricas
    for c in ["Close","Open","High","Low","Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df['close'] = df['Close']
    df = df.dropna(subset=['close']).copy()

    # retornos
    df['ret_1d'] = df['close'].pct_change()
    df['ret_5d'] = df['close'].pct_change(5)

    # medias móveis e diferença
    df['sma_5'] = df['close'].rolling(5).mean()
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_diff'] = df['sma_5'] - df['sma_20']

    # volatilidade
    df['vol_10'] = df['ret_1d'].rolling(10).std()

    # RSI 14
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down
    df['rsi_14'] = 100 - (100 / (1 + rs))

    # ATR 14 (simplificado)
    df['high'] = df['High']
    df['low'] = df['Low']
    df['prev_close'] = df['close'].shift(1)
    df['tr'] = pd.concat([
        (df['high'] - df['low']).abs(),
        (df['high'] - df['prev_close']).abs(),
        (df['low'] - df['prev_close']).abs()
    ], axis=1).max(axis=1)
    df['atr_14'] = df['tr'].rolling(14).mean()

    # momentum
    df['mom_10'] = df['close'].pct_change(10)
    df['mom_20'] = df['close'].pct_change(20)

    # target (usar apenas para treino/label)
    df['target'] = df['close'].shift(-horizon) / df['close'] - 1

    return df.dropna()
