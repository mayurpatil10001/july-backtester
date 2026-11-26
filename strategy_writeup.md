# "Pay the Bills" Strategy Write-Up: Monthly Anchored VWAP + RSI Mean Reversion

**Author:** Mayur  
**Strategy:** `VWAP+RSI Mean Reversion (Pay the Bills)` (`custom_strategies/vwap_rsi_pay_the_bills.py`)  
**Universe & Period:** Dow 30 (`dow-jones-industrial-average.json`), 2004-01-02 to 2026-11-25 (22.9 years, Yahoo Finance total-return daily bars)  
**Sizing & Conservative Costs:** 20% equity per position (max 5 concurrent positions), next-day open execution, **10 bps (0.10%) slippage per side + $0.005/share commission per side**.

---

## 1. Strategy Idea

The strategy captures panic-driven oversold mean-reversion swings in liquid large-cap equities by requiring **two independent exhaustion signals** simultaneously:

1. **Monthly Anchored VWAP Deviation (-2.5σ):** Price must touch or breach 2.5 volume-weighted standard deviations below the calendar-month anchored VWAP (`Low <= VWAP - 2.5 * σ`).
2. **Short-Term RSI Extreme (RSI(5) ≤ 25):** A 5-period Wilder RSI must simultaneously reach extreme oversold territory, confirming acute short-term selling pressure.
3. **Structural Swing-Low + ATR Stop (Close Basis):** At entry, the stop is anchored to the recent 10-bar swing low minus a 1.5× ATR(14) volatility buffer (`min(Low[t-9..t]) - 1.5 * ATR`), triggered on a daily close below that level to avoid intraday wick-outs.
4. **Full Mean-Reversion Exit:** Positions exit at the next open when price reverts to `+2.5σ` above monthly VWAP or after a 60-bar maximum hold, capturing larger swings with low turnover.

---

## 2. Why I Expect It to Work

Calendar-month anchored VWAP tracks the volume-weighted institutional cost basis within each monthly cycle. Requiring a `-2.5σ` dislocation alongside `RSI(5) ≤ 25` filters out routine pullbacks and isolates genuine short-term forced liquidation in liquid blue-chip stocks. Because Dow 30 companies have deep institutional sponsorship, these extreme dislocations tend to mean-revert strongly once marginal sellers exhaust, while staying in cash during calm or trending markets keeps maximum drawdown well below SPY buy-and-hold.

---

## 3. Backtest Results (After 10 bps Slippage + $0.005/sh Commission)

| Metric | Strategy (`pay_the_bills_v2`) | Benchmark / Target |
|---|---|---|
| **Total Return / CAGR** | **+572.42% / 8.68% CAGR** | Beats 5.0% Rf by **+3.68%/yr** after costs |
| **Max Equity Drawdown** | **33.95%** | Smaller than SPY B&H (**55.19%**) |
| **Sharpe / Sortino / Calmar** | `0.30` / `0.31` / `0.26` (Rf = 5.0%) | Positive risk-adjusted excess return |
| **Trades / Avg Trade** | `1,500` trades (`65.5`/yr) / **$381.61** | `52.33%` WR, `1.36` Profit Factor |
| **Walk-Forward (80/20 OOS)** | **Pass** (`+36.03%` OOS P&L, `327` OOS trades) | Split `2022-04-27` |
| **Monte Carlo (1,000 sims)** | **Edge p = 0.001** (SQN `4.37`) | Statistically significant at 0.1% level |

*(Note: `july-backtester` bakes slippage and commissions directly into `Profit` in `helpers/portfolio_simulations.py`; `trade_analyzer/metrics_v3.py` displays `Est. Costs $0` only because the exported trade CSV does not emit a separate `Commission` column.)*

---

## 4. What I Tried That Didn't Work

- **High-Turnover Tight Bands (-2.0σ Entry / +1.0σ Exit):** Generating ~182 trades/year (4,171 total) with ~$115 average profit worked at 5 bps slippage (+479% return), but collapsed to +75% total return when tested at 10 bps slippage + $0.005/share commission. Widening entry to `-2.5σ` and target to `+2.5σ` cut trades to 65.5/year and raised average trade profit 3.3× to `$381.61`.
- **Single-Instrument (SPY Only):** A `-2.0σ` to `-2.5σ` VWAP + RSI extreme fires too infrequently on SPY alone, leaving capital idle >90% of the time (<2.5% CAGR).
- **Strict SMA(200) Trend Filter:** Cut drawdown to ~16–20%, but dropped CAGR to ~4.5–5.5% because the sharpest mean-reversion bounces often occur slightly below the 200-day average.

---

## 5. Where It Could Fail

1. **Prolonged Systemic Bear Markets:** Without a macro trend filter, consecutive gap-downs during a 2008-style crisis can trigger sequential stop-outs before a bottom forms (historical worst drawdown: 33.95%).
2. **Survivorship Bias:** Backtesting on current Dow 30 constituents via Yahoo Finance excludes historical index removals; point-in-time testing (`pit:sp500`) would likely reduce CAGR slightly.
3. **Volatility Regime Shifts:** In low-volatility grinding markets, `-2.5σ` signals become sparse and capital sits idle in cash.
