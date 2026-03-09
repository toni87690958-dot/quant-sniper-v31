import pandas as pd
import numpy as np

def build_equity_dataframe(history_equity, initial_capital):
    eq_df = pd.DataFrame(history_equity).set_index('Date')
    eq_df.index = pd.to_datetime(eq_df.index)

    eq_df['Returns'] = eq_df['Equity'].pct_change().fillna(0)
    eq_df['SPY_Returns'] = eq_df['SPY_Close'].pct_change().fillna(0)
    eq_df['SPY_Equity'] = initial_capital * (1 + eq_df['SPY_Returns']).cumprod()
    return eq_df

def calculate_performance_metrics(eq_df, initial_capital, risk_free=0.02):
    years = (eq_df.index[-1] - eq_df.index[0]).days / 365.25
    ann_return = (eq_df['Equity'].iloc[-1] / initial_capital) ** (1 / years) - 1
    spy_ann_return = (eq_df['SPY_Equity'].iloc[-1] / initial_capital) ** (1 / years) - 1

    daily_rf = risk_free / 252
    ann_volatility = eq_df['Returns'].std() * np.sqrt(252)
    spy_ann_volatility = eq_df['SPY_Returns'].std() * np.sqrt(252)

    sharpe = (eq_df['Returns'].mean() - daily_rf) / eq_df['Returns'].std() * np.sqrt(252)
    tracking_error = (eq_df['Returns'] - eq_df['SPY_Returns']).std() * np.sqrt(252)
    information_ratio = (ann_return - spy_ann_return) / tracking_error if tracking_error != 0 else 0

    cov_matrix = np.cov(eq_df['Returns'], eq_df['SPY_Returns'])
    beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] != 0 else 1
    alpha = ann_return - (risk_free + beta * (spy_ann_return - risk_free))

    running_max = eq_df['Equity'].cummax()
    max_dd = ((eq_df['Equity'] / running_max) - 1).min()
    spy_max_dd = ((eq_df['SPY_Equity'] / eq_df['SPY_Equity'].cummax()) - 1).min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

    monthly_returns = eq_df['Equity'].resample('ME').last().pct_change().dropna()
    max_monthly_loss = monthly_returns.min() if not monthly_returns.empty else 0

    return {
        'ann_return': ann_return,
        'spy_ann_return': spy_ann_return,
        'ann_volatility': ann_volatility,
        'spy_ann_volatility': spy_ann_volatility,
        'sharpe': sharpe,
        'information_ratio': information_ratio,
        'alpha': alpha,
        'beta': beta,
        'max_dd': max_dd,
        'spy_max_dd': spy_max_dd,
        'calmar': calmar,
        'max_monthly_loss': max_monthly_loss,
        'daily_rf': daily_rf,
    }

def calculate_trade_stats(trades):
    trade_df = pd.DataFrame(trades)

    if trade_df.empty:
        return {
            'trade_df': trade_df,
            'win_rate': 0,
            'consecutive_losses': 0,
            'bull_win_rate': 0,
            'bear_win_rate': 0,
            'trade_count': 0,
        }

    win_rate = len(trade_df[trade_df['return'] > 0]) / len(trade_df)

    trade_df['is_loss'] = trade_df['return'] < 0
    consecutive_losses = (
        trade_df['is_loss'] *
        (trade_df['is_loss'].groupby(
            (trade_df['is_loss'] != trade_df['is_loss'].shift()).cumsum()
        ).cumcount() + 1)
    ).max()

    bull_trades = trade_df[trade_df['market_regime'] == 'BULL']
    bear_trades = trade_df[trade_df['market_regime'] == 'BEAR']

    bull_win_rate = len(bull_trades[bull_trades['return'] > 0]) / len(bull_trades) if not bull_trades.empty else 0
    bear_win_rate = len(bear_trades[bear_trades['return'] > 0]) / len(bear_trades) if not bear_trades.empty else 0

    return {
        'trade_df': trade_df,
        'win_rate': win_rate,
        'consecutive_losses': consecutive_losses,
        'bull_win_rate': bull_win_rate,
        'bear_win_rate': bear_win_rate,
        'trade_count': len(trade_df),
    }

def calculate_walk_forward_metrics(eq_df, end_date, daily_rf):
    splits = {
        "IS (2018-2021)": eq_df.loc['2018-01-01':'2021-12-31'],
        "OOS 1 (2022)": eq_df.loc['2022-01-01':'2022-12-31'],
        "OOS 2 (2023-2026)": eq_df.loc['2023-01-01':end_date]
    }

    split_metrics = {}
    for name, split_df in splits.items():
        if split_df.empty:
            continue
        sp_ret = split_df['Returns']
        split_metrics[name] = ((sp_ret.mean() - daily_rf) / sp_ret.std() * np.sqrt(252)) if sp_ret.std() != 0 else 0

    return split_metrics
