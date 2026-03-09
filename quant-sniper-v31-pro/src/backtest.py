import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==========================
# 1. 核心配置与参数 (8年周期跨度)
# ==========================
ALPHA_UNIVERSE = ['NVDA', 'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'TSLA']
MARKET_INDEX = 'SPY'
START_DATE = "2018-01-01"
END_DATE = "2026-03-05"
INITIAL_CAPITAL = 100000.0

TOP_N = 2                   
RISK_PER_TRADE = 0.02       
POS_CAP_SUPER = 0.40        
POS_CAP_NORMAL = 0.25       
SIZING_HARD_STOP = 0.08     
SIZING_ATR_MULT = 1.8       

TRAIL_ATR_MULT_BASE = 2.5
TRAIL_ATR_MULT_TURBO = 3.2
ADX_TURBO = 40              
ADX_SUPER = 35              
FAILURE_LOOKBACK = 7  

# ==========================
# 2. 指标计算 (严格 shift 避免未来函数)
# ==========================
def rma(series, period):
    return series.ewm(alpha=1/period, adjust=False).mean()

def calc_all_indicators(df):
    df = df.copy()
    df['tr'] = np.maximum(df['High'] - df['Low'],
               np.maximum(abs(df['High'] - df['Close'].shift(1)),
                          abs(df['Low'] - df['Close'].shift(1))))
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

# ==========================
# 3. 核心回测引擎
# ==========================
def run_backtest():
    print(f"⏳ 正在拉取 {START_DATE} 至 {END_DATE} 的数据并计算特征...")
    raw_data = {}
    for sym in ALPHA_UNIVERSE + [MARKET_INDEX]:
        df = yf.download(sym, start=START_DATE, end=END_DATE, progress=False)
        if df.empty: continue
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
        
        if sym == MARKET_INDEX:
            df['sma200'] = df['Close'].rolling(200).mean()
            raw_data[sym] = df.dropna()
        else:
            raw_data[sym] = calc_all_indicators(df)
            
    dates = raw_data[MARKET_INDEX].index
    for sym in ALPHA_UNIVERSE:
        if sym in raw_data: dates = dates.intersection(raw_data[sym].index)
    dates = sorted(list(dates))
    
    cash = INITIAL_CAPITAL
    positions = {}
    history_equity = []
    trades = []
    penalty_days_left = 0
    
    print("🚀 开始逐日撮合，执行事件驱动回测...")
    
    for i in range(1, len(dates)):
        today, yesterday = dates[i], dates[i-1]
        
        # 获取大盘环境 (基于 T-1 判定今日环境，坚决杜绝未来函数)
        spy_y_close = raw_data[MARKET_INDEX].loc[yesterday, 'Close']
        spy_y_sma200 = raw_data[MARKET_INDEX].loc[yesterday, 'sma200']
        market_regime = 'BULL' if spy_y_close > spy_y_sma200 else 'BEAR'
        
        today_equity = cash
        for sym, pos in positions.items():
            today_equity += pos['qty'] * raw_data[sym].loc[today, 'Open']
        
        sold_today = []
        # --- 日内止损与出场监控 ---
        for sym in list(positions.keys()):
            pos = positions[sym]
            df = raw_data[sym]
            
            y_close = df.loc[yesterday, 'Close']
            y_atr = df.loc[yesterday, 'atr']
            y_adx = df.loc[yesterday, 'adx']
            
            t_open = df.loc[today, 'Open']
            t_low = df.loc[today, 'Low']
            t_high = df.loc[today, 'High']
            
            mult = TRAIL_ATR_MULT_TURBO if y_adx > ADX_TURBO else TRAIL_ATR_MULT_BASE
            pl_pct = (y_close - pos['entry']) / pos['entry']
            stop_profit = pos['entry'] * 1.10 if pl_pct > 0.25 else 0
            stop_trail = pos['hwm'] - (mult * y_atr)
            stop_hard = pos['entry'] * (1 - SIZING_HARD_STOP)
            
            calc_stop = max(stop_trail, stop_hard, stop_profit)
            
            if t_low <= calc_stop:
                exec_price = t_open if t_open < calc_stop else calc_stop
                cash += pos['qty'] * exec_price
                is_loss = exec_price < pos['entry']
                
                if is_loss and (calc_stop == stop_hard or calc_stop == stop_trail):
                    penalty_days_left = FAILURE_LOOKBACK
                    
                trades.append({
                    'sym': sym, 'entry': pos['entry'], 'exit': exec_price,
                    'qty': pos['qty'], 'return': (exec_price / pos['entry']) - 1,
                    'reason': 'STOP_LOSS' if is_loss else 'STOP_PROFIT',
                    'market_regime': market_regime
                })
                del positions[sym]
                sold_today.append(sym)
                continue
            
            if t_high > pos['hwm']: positions[sym]['hwm'] = t_high
                
        # --- 动能轮动淘汰 ---
        candidates = []
        for sym in ALPHA_UNIVERSE:
            if sym in raw_data:
                candidates.append({
                    'sym': sym, 'mom': raw_data[sym].loc[yesterday, 'mom'],
                    'adx': raw_data[sym].loc[yesterday, 'adx'], 'rsi': raw_data[sym].loc[yesterday, 'rsi']
                })
        candidates.sort(key=lambda x: x['mom'], reverse=True)
        top_syms = [x['sym'] for x in candidates[:TOP_N]]
        
        for sym in list(positions.keys()):
            if sym in sold_today: continue
            cand = next((x for x in candidates if x['sym'] == sym), None)
            if not cand: continue
            
            if sym not in top_syms and (cand['mom'] < 0 or cand['adx'] < 15) and cand['rsi'] < 50:
                exec_price = raw_data[sym].loc[today, 'Open']
                cash += positions[sym]['qty'] * exec_price
                trades.append({
                    'sym': sym, 'entry': positions[sym]['entry'], 'exit': exec_price,
                    'qty': positions[sym]['qty'], 'return': (exec_price / positions[sym]['entry']) - 1,
                    'reason': 'ROTATION', 'market_regime': market_regime
                })
                del positions[sym]
                sold_today.append(sym)
                
        # --- 寻找买点 ---
        if penalty_days_left > 0:
            penalty_days_left -= 1
            curr_top_n, curr_risk = 1, 0.01
        else:
            curr_top_n, curr_risk = TOP_N, RISK_PER_TRADE
            
        if market_regime == 'BULL':
            for i, cand in enumerate(candidates):
                if i >= curr_top_n: break
                sym = cand['sym']
                if sym in positions or sym in sold_today: continue
                
                df = raw_data[sym]
                y_st = df.loc[yesterday]
                
                if y_st['Close'] > y_st['sma50'] and 45 < y_st['rsi'] < 85 and y_st['Close'] >= y_st['prev_20_high']:
                    risk_dist = max(y_st['Close'] * SIZING_HARD_STOP, y_st['atr'] * SIZING_ATR_MULT)
                    qty = int((today_equity * curr_risk) / risk_dist)
                    
                    is_super = (i == 0 and y_st['adx'] > ADX_SUPER and penalty_days_left == 0)
                    max_val = today_equity * (POS_CAP_SUPER if is_super else POS_CAP_NORMAL)
                    
                    t_open = df.loc[today, 'Open']
                    if qty * t_open > max_val: qty = int(max_val / t_open)
                    
                    est_cost = qty * t_open
                    if est_cost <= cash * 0.95 and qty > 0: 
                        positions[sym] = {'qty': qty, 'entry': t_open, 'hwm': t_open}
                        cash -= est_cost

        close_equity = cash
        for sym, pos in positions.items():
            close_equity += pos['qty'] * raw_data[sym].loc[today, 'Close']
        
        history_equity.append({
            'Date': today, 'Equity': close_equity, 'SPY_Close': raw_data[MARKET_INDEX].loc[today, 'Close']
        })

    # ==========================
    # 4. 指标统计与绩效计算
    # ==========================
    eq_df = pd.DataFrame(history_equity).set_index('Date')
    eq_df.index = pd.to_datetime(eq_df.index)
    
    eq_df['Returns'] = eq_df['Equity'].pct_change().fillna(0)
    eq_df['SPY_Returns'] = eq_df['SPY_Close'].pct_change().fillna(0)
    
    # 归一化基准曲线计算
    eq_df['SPY_Equity'] = INITIAL_CAPITAL * (1 + eq_df['SPY_Returns']).cumprod()
    
    years = (eq_df.index[-1] - eq_df.index[0]).days / 365.25
    ann_return = (eq_df['Equity'].iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
    spy_ann_return = (eq_df['SPY_Equity'].iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
    
    risk_free = 0.02
    daily_rf = risk_free / 252 
    
    # 年化波动率
    ann_volatility = eq_df['Returns'].std() * np.sqrt(252)
    spy_ann_volatility = eq_df['SPY_Returns'].std() * np.sqrt(252)
    
    # 夏普与超额指标
    sharpe = (eq_df['Returns'].mean() - daily_rf) / eq_df['Returns'].std() * np.sqrt(252)
    tracking_error = (eq_df['Returns'] - eq_df['SPY_Returns']).std() * np.sqrt(252)
    information_ratio = (ann_return - spy_ann_return) / tracking_error if tracking_error != 0 else 0
    
    # CAPM Alpha & Beta
    cov_matrix = np.cov(eq_df['Returns'], eq_df['SPY_Returns'])
    beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] != 0 else 1
    alpha = ann_return - (risk_free + beta * (spy_ann_return - risk_free))
    
    # 回撤计算
    running_max = eq_df['Equity'].cummax()
    max_dd = ((eq_df['Equity'] / running_max) - 1).min()
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0
    
    # 月度最大亏损 (pandas新版本resample使用'ME')
    monthly_returns = eq_df['Equity'].resample('ME').last().pct_change().dropna()
    max_monthly_loss = monthly_returns.min()
    
    # 交易级别统计
    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        win_rate = len(trade_df[trade_df['return'] > 0]) / len(trade_df)
        
        # 统计连续亏损次数
        trade_df['is_loss'] = trade_df['return'] < 0
        consecutive_losses = (trade_df['is_loss'] * (trade_df['is_loss'].groupby((trade_df['is_loss'] != trade_df['is_loss'].shift()).cumsum()).cumcount() + 1)).max()
        
        # 区分牛熊环境胜率
        bull_trades = trade_df[trade_df['market_regime'] == 'BULL']
        bear_trades = trade_df[trade_df['market_regime'] == 'BEAR']
        bull_win_rate = len(bull_trades[bull_trades['return'] > 0]) / len(bull_trades) if not bull_trades.empty else 0
        bear_win_rate = len(bear_trades[bear_trades['return'] > 0]) / len(bear_trades) if not bear_trades.empty else 0
    else:
        win_rate = consecutive_losses = bull_win_rate = bear_win_rate = 0

    # 样本内外切片测算 (Walk-Forward Split)
    splits = {
        "IS 样本内 (2018-2021) [放水牛市]": eq_df.loc['2018-01-01':'2021-12-31'],
        "OOS 1 测试集 (2022) [极限熊市]": eq_df.loc['2022-01-01':'2022-12-31'],
        "OOS 2 测试集 (2023-2026) [极化修复]": eq_df.loc['2023-01-01':END_DATE]
    }
    split_metrics = {}
    for name, split_df in splits.items():
        if split_df.empty: continue
        sp_ret = split_df['Returns']
        split_metrics[name] = (sp_ret.mean() - daily_rf) / sp_ret.std() * np.sqrt(252) if sp_ret.std() != 0 else 0

    # --- 打印报告 ---
    print("\n" + "="*50)
    print("📈 Guardian V31.2 机构级风险评测报告 (2018-2026)")
    print("="*50)
    print(f"整体区间: {START_DATE} -> {END_DATE}")
    print(f"初始资金: ${INITIAL_CAPITAL:,.2f} -> 最终净值: ${eq_df['Equity'].iloc[-1]:,.2f}")
    print("-" * 50)
    print("【收益与基准对比】")
    print(f"策略年化收益 (CAGR):   {ann_return:.2%}  |  SPY基准: {spy_ann_return:.2%}")
    print(f"超额收益 (Excess):     {ann_return - spy_ann_return:.2%}")
    print(f"信息比率 (IR):         {information_ratio:.2f}")
    print(f"CAPM Alpha (绝对):     {alpha:.2%}")
    print("-" * 50)
    print("【系统性风险指标】")
    print(f"最大回撤 (Max DD):     {max_dd:.2%} (策略) vs {((eq_df['SPY_Equity']/eq_df['SPY_Equity'].cummax())-1).min():.2%} (SPY)")
    print(f"年化波动率 (Vol):     {ann_volatility:.2%} (策略) vs {spy_ann_volatility:.2%} (SPY)")
    print(f"Beta (市场敏感度):     {beta:.2f} (<1表明抗跌，>1表明进攻性强)")
    print(f"单月最大亏损:         {max_monthly_loss:.2%}")
    print(f"最大连续亏损次数:     {consecutive_losses} 次")
    print("-" * 50)
    print("【交易行为特征】")
    print(f"总体胜率:             {win_rate:.2%} (总交易 {len(trades)} 次)")
    print(f"牛市环境胜率:         {bull_win_rate:.2%} (SPY > SMA200)")
    print(f"熊市环境胜率:         {bear_win_rate:.2%} (SPY < SMA200)")
    print("-" * 50)
    print("【样本内外交叉验证 (Walk-Forward Analysis)】")
    for name, shp in split_metrics.items():
        print(f"{name:<30} | Sharpe: {shp:.2f}")
    print("="*50)
    
    # 绘制资金对比曲线
    plt.figure(figsize=(14, 7))
    plt.plot(eq_df.index, eq_df['Equity'], label='Strategy Equity (Guardian V31)', color='#1f77b4', linewidth=1.5)
    plt.plot(eq_df.index, eq_df['SPY_Equity'], label='Benchmark (SPY)', color='#ff7f0e', alpha=0.8, linestyle='--')
    plt.title('Guardian V31.2 vs S&P 500 (2018-2026 Walk-Forward Test)', fontsize=14)
    plt.ylabel('Portfolio Value ($)', fontsize=12)
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=12)
    plt.fill_between(eq_df.index, eq_df['Equity'], eq_df['SPY_Equity'], where=(eq_df['Equity'] > eq_df['SPY_Equity']), color='green', alpha=0.1)
    plt.fill_between(eq_df.index, eq_df['Equity'], eq_df['SPY_Equity'], where=(eq_df['Equity'] <= eq_df['SPY_Equity']), color='red', alpha=0.1)
    plt.show()

if __name__ == "__main__":
    run_backtest()