# custom_strategies/vwap_rsi_pay_the_bills.py
"""
VWAP + RSI Extreme Mean Reversion ("Pay the Bills" Strategy)

A low-turnover, institutional mean-reversion strategy designed to beat cash/T-bills
after realistic transaction costs while keeping maximum drawdown well below SPY.

Strategy Mechanics:
-------------------
1. Monthly Anchored VWAP & Volatility Bands (±2.5 sigma):
   Computes a calendar-month anchored VWAP and volume-weighted standard deviation
   bands. Entering only at -2.5 sigma filters out minor noise and targets genuine
   selling exhaustion, cutting turnover by >3x compared to tighter bands.

2. RSI Extreme Exhaustion (RSI(5) <= 25):
   A 5-period Wilder RSI must simultaneously reach extreme oversold territory
   (<= 25), confirming acute short-term momentum capitulation.

3. Structural Swing Low + ATR Stop (Close Basis):
   Stop loss is anchored to the recent 10-bar swing low minus a 1.5x ATR(14)
   volatility buffer, triggered on a daily close below that level to avoid
   intraday wick-outs.

4. Mean-Reversion Profit Target (+2.5 sigma) & Time Stop:
   Holds for full mean-reversion to the +2.5 sigma upper monthly VWAP band (or
   exits after 60 bars), maximizing average profit per trade so returns remain
   resilient after commissions and slippage.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from helpers.registry import register_strategy
from helpers.timeframe_utils import get_bars_for_period
from helpers.indicators import calculate_atr
from config import CONFIG

_TF = CONFIG.get("timeframe", "D")
_MUL = CONFIG.get("timeframe_multiplier", 1)


def compute_monthly_vwap_bands(df: pd.DataFrame, num_std: float = 2.5):
    """Compute calendar-month anchored VWAP and volume-weighted std dev bands."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].astype(float)
    pv = tp * vol

    idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
    grp = idx.to_period("M")

    s_pv = pd.Series(pv.to_numpy(dtype=float), index=idx)
    s_v = pd.Series(vol.to_numpy(dtype=float), index=idx)
    s_tp = pd.Series(tp.to_numpy(dtype=float), index=idx)

    cum_pv = s_pv.groupby(grp).cumsum()
    cum_v = s_v.groupby(grp).cumsum().replace(0, np.nan)
    vwap = cum_pv / cum_v

    cum_pv2 = (s_v * (s_tp ** 2)).groupby(grp).cumsum()
    var = (cum_pv2 / cum_v) - (vwap ** 2)
    std = np.sqrt(np.maximum(var.to_numpy(), 0.0))

    vwap_arr = vwap.to_numpy()
    upper_band = vwap_arr + num_std * std
    lower_band = vwap_arr - num_std * std
    return (
        pd.Series(vwap_arr, index=df.index),
        pd.Series(upper_band, index=df.index),
        pd.Series(lower_band, index=df.index),
    )


def vwap_rsi_mean_reversion_logic(
    df: pd.DataFrame,
    num_std: float = 2.5,
    rsi_length: int = 5,
    rsi_oversold: float = 25.0,
    swing_bars: int = 10,
    atr_mult: float = 1.5,
    max_hold_bars: int = 60,
    use_trend_filter: bool = False,
    ma_filter_period: int = 200,
) -> pd.DataFrame:
    """Stateful simulation of Monthly Anchored VWAP + RSI Mean Reversion."""
    df = df.copy()

    vwap, upper_band, lower_band = compute_monthly_vwap_bands(df, num_std=num_std)
    df["VWAP"] = vwap
    df["UpperBand"] = upper_band
    df["LowerBand"] = lower_band

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1.0 / rsi_length, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1.0 / rsi_length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    df = calculate_atr(df, period=14)

    if use_trend_filter:
        sma = df["Close"].rolling(window=ma_filter_period).mean()
        trend_ok = (df["Close"] > sma).to_numpy()
    else:
        trend_ok = np.ones(len(df), dtype=bool)

    c_arr = df["Close"].to_numpy(dtype=float)
    l_arr = df["Low"].to_numpy(dtype=float)
    vwap_arr = vwap.to_numpy(dtype=float)
    ub_arr = upper_band.to_numpy(dtype=float)
    lb_arr = lower_band.to_numpy(dtype=float)
    rsi_arr = df["RSI"].to_numpy(dtype=float)
    atr_arr = df["ATR"].to_numpy(dtype=float)

    signals = np.zeros(len(df), dtype=int)
    in_pos = False
    stop_price = 0.0
    entry_bar_idx = 0

    warmup = max(rsi_length, swing_bars, ma_filter_period if use_trend_filter else 20) + 1

    for i in range(warmup, len(df)):
        ci = c_arr[i]
        li = l_arr[i]
        ri = rsi_arr[i]
        vi = vwap_arr[i]
        ubi = ub_arr[i]
        lbi = lb_arr[i]
        ai = atr_arr[i]

        if np.isnan(vi) or np.isnan(ri) or np.isnan(lbi) or np.isnan(ubi) or np.isnan(ai):
            continue

        if in_pos:
            bars_held = i - (entry_bar_idx + 1)

            # 1. Structural swing low + ATR stop (close basis)
            if ci < stop_price:
                signals[i] = -1
                in_pos = False
                continue

            # 2. Mean-reversion profit target (+2.5 sigma VWAP) or max hold
            if ci >= ubi or bars_held >= max_hold_bars:
                signals[i] = -1
                in_pos = False
                continue

            signals[i] = 1
            continue

        # Entry: Price touches/breaks -2.5 sigma monthly VWAP AND RSI <= 25
        if trend_ok[i] and (li <= lbi) and (ri <= rsi_oversold):
            in_pos = True
            entry_bar_idx = i
            swing_low = float(np.min(l_arr[max(0, i - swing_bars + 1) : i + 1]))
            stop_price = swing_low - atr_mult * ai
            signals[i] = 1

    df["Signal"] = signals
    return df


@register_strategy(
    name="VWAP+RSI Mean Reversion (Pay the Bills)",
    dependencies=[],
    params={
        "num_std": 2.5,
        "rsi_length": get_bars_for_period("5d", _TF, _MUL),
        "rsi_oversold": 25.0,
        "swing_bars": 10,
        "atr_mult": 1.5,
        "max_hold_bars": 60,
        "use_trend_filter": False,
        "ma_filter_period": get_bars_for_period("200d", _TF, _MUL),
    },
)
def vwap_rsi_pay_the_bills_strategy(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Monthly Anchored VWAP 2.5-Sigma + RSI Extreme Mean Reversion."""
    return vwap_rsi_mean_reversion_logic(
        df,
        num_std=kwargs.get("num_std", 2.5),
        rsi_length=kwargs.get("rsi_length", 5),
        rsi_oversold=kwargs.get("rsi_oversold", 25.0),
        swing_bars=kwargs.get("swing_bars", 10),
        atr_mult=kwargs.get("atr_mult", 1.5),
        max_hold_bars=kwargs.get("max_hold_bars", 60),
        use_trend_filter=kwargs.get("use_trend_filter", False),
        ma_filter_period=kwargs.get("ma_filter_period", 200),
    )
