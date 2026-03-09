
# Quant Sniper V31.2
### Multi‑Strategy US Equity Quant Research Engine

A research-oriented systematic trading framework focusing on **trend following, momentum rotation, and institutional-grade risk control**.

Author: Junpei Zhao

---

# Strategy Overview

Universe

NVDA, AAPL, MSFT, AMZN, GOOGL, META, TSLA

Benchmark

SPY (S&P 500 ETF)

Core Research Ideas

• Market regime filter using SPY 200-day moving average  
• Momentum ranking and rotation  
• Breakout confirmation  
• ATR-based position sizing  
• Hard stop + trailing stop  
• Failure cooldown mechanism  
• Walk-forward validation  

---

# Architecture

Market Data  
↓  
Feature Engine (Indicators / Momentum / ATR / RSI)  
↓  
Signal Engine (Breakout + Ranking)  
↓  
Portfolio Construction  
↓  
Execution Engine  
↓  
Risk Engine (ATR stop / hard stop / regime filter)

---

# Backtest Period

2018-01-01 → 2026-03-05

Initial Capital

100,000 USD

---

# Performance Summary

CAGR: **14.48%**  
Sharpe Ratio: **1.30**  
Max Drawdown: **-13.36%**  
Volatility: **12.97%**  
Beta vs SPY: **0.19**  
Calmar Ratio: **1.08**

Trades: 145  
Win Rate: 48.97%

---

# Equity Curve

![Equity Curve](results/equity_curve.png)

---

# Performance Report

![Report](results/performance_report.png)

---

# Walk‑Forward Validation

IS (2018‑2021) Sharpe ≈ 1.27  
OOS 1 (2022 Bear Market) Sharpe ≈ -0.85  
OOS 2 (2023‑2026 Recovery) Sharpe ≈ 1.03

---

# Project Structure

```
quant-sniper-v31
│
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src
│   ├── indicators.py
│   ├── backtest.py
│   └── metrics.py
│
├── results
│   ├── equity_curve.png
│   └── performance_report.png
│
├── data
└── notebooks
```

---

# Installation

pip install -r requirements.txt

---

# Run Backtest

python main.py

---

# Disclaimer

This repository is for **research and educational purposes only**.

Backtest results do not include full transaction costs, liquidity constraints, or real-world execution risks.
