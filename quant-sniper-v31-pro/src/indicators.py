import pandas as pd
import numpy as np

def rma(series, period):
    return series.ewm(alpha=1/period, adjust=False).mean()

def calc_all_indicators(df):
    df = df.copy()

    df['tr'] = np.maximum(
        df['High'] - df['Low'],
        np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        )
    )
    df['atr'] = rma(df['tr'], 14)

    delta = df['Close'].diff()
    gain = rma(delta.clip(lower=0), 14)
    loss = rma(-1 * delta.clip(upper=0), 14)
    df['rsi'] = np.where(loss == 0, 100, 100 - (100 / (1 + gain / loss)))

    up_m = df['High'] - df['High'].shift(1)
    down_m = df['Low'].shift(1) - df['Low']
    p_dm = np.where((up_m > down_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((down_m > up_m) & (down_m > 0), down_m, 0.0)

    tr_s = rma(df['tr'], 14)
    p_di = 100 * rma(pd.Series(p_dm, index=df.index), 14) / (tr_s + 1e-9)
    m_di = 100 * rma(pd.Series(m_dm, index=df.index), 14) / (tr_s + 1e-9)
    dx = (abs(p_di - m_di) / (p_di + m_di + 1e-9)) * 100
    df['adx'] = rma(dx, 14)

    df['sma50'] = df['Close'].rolling(50).mean()
    df['sma200'] = df['Close'].rolling(200).mean()
    df['mom'] = df['Close'] / df['Close'].shift(20) - 1
    df['prev_20_high'] = df['High'].shift(1).rolling(20).max()

    return df.dropna()
