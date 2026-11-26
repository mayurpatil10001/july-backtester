"""
Refined VWAP + RSI Mean Reversion Strategy Evaluation
"""
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.yahoo_service import get_price_data
from helpers.indicators import calculate_atr

def test_refined_strategy(df, vwap_window=20, num_std=2.0, rsi_length=5, rsi_oversold=25, exit_mode="vwap", atr_mult=1.5, use_sma200=True):
    df = df.copy()
    
    # 1. VWAP + Bands
    tp = (df['High'] + df['Low'] + df['Close']) / 3.0
    pv = tp * df['Volume']
    rolling_pv = pv.rolling(window=vwap_window).sum()
    rolling_vol = df['Volume'].rolling(window=vwap_window).sum()
    vwap = rolling_pv / rolling_vol.replace(0, np.nan)
    
    diff_sq = (tp - vwap) ** 2
    weighted_diff_sq = (df['Volume'] * diff_sq).rolling(window=vwap_window).sum()
    vwap_std = np.sqrt(weighted_diff_sq / rolling_vol.replace(0, np.nan))
    lower_band = vwap - num_std * vwap_std
    upper_band = vwap + num_std * vwap_std
    
    # 2. RSI
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1/rsi_length, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/rsi_length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    
    # 3. ATR
    df = calculate_atr(df, period=14)
    
    # 4. SMA 200 Trend Filter
    df['SMA200'] = df['Close'].rolling(window=200).mean()
    
    df['VWAP'] = vwap
    df['LowerBand'] = lower_band
    df['RSI'] = rsi
    
    signals = pd.Series(0, index=df.index)
    in_pos = False
    stop_price = 0.0
    entry_price = 0.0
    
    trades = []
    
    for i in range(200, len(df)):
        c = df['Close'].iloc[i]
        l = df['Low'].iloc[i]
        h = df['High'].iloc[i]
        r = df['RSI'].iloc[i]
        v = df['VWAP'].iloc[i]
        lb = df['LowerBand'].iloc[i]
        atr = df['ATR'].iloc[i]
        sma200 = df['SMA200'].iloc[i]
        
        if pd.isna(v) or pd.isna(r) or pd.isna(lb) or pd.isna(atr):
            continue
            
        if in_pos:
            # Check exit
            exit_triggered = False
            exit_reason = ""
            
            # Stop loss
            if l <= stop_price:
                exit_triggered = True
                exit_reason = "stop"
            elif exit_mode == "vwap" and c >= v:
                exit_triggered = True
                exit_reason = "target_vwap"
            elif exit_mode == "rsi" and r >= 65:
                exit_triggered = True
                exit_reason = "target_rsi"
            elif exit_mode == "both" and (c >= v or r >= 65):
                exit_triggered = True
                exit_reason = "target_both"
                
            if exit_triggered:
                # Next open exit
                if i + 1 < len(df):
                    exit_px = df['Open'].iloc[i+1]
                    pnl = (exit_px - entry_price) / entry_price
                    trades.append({"pnl": pnl, "reason": exit_reason, "date": df.index[i]})
                in_pos = False
                signals.iloc[i] = -1
                continue
            else:
                signals.iloc[i] = 1
                continue
                
        # Check Entry
        trend_ok = (c > sma200) if use_sma200 else True
        if trend_ok and (l <= lb) and (r <= rsi_oversold):
            in_pos = True
            # Entry at next open
            if i + 1 < len(df):
                entry_price = df['Open'].iloc[i+1]
            else:
                entry_price = c
            # Swing low stop with ATR cushion
            recent_swing_low = df['Low'].iloc[i-5:i+1].min()
            stop_price = recent_swing_low - (atr * atr_mult)
            signals.iloc[i] = 1
            
    if trades:
        pnls = [t['pnl'] for t in trades]
        wins = [p for p in pnls if p > 0]
        wr = len(wins) / len(pnls)
        cum_ret = np.prod([1 + p for p in pnls]) - 1
        
        # Calculate max drawdown of compounded trade series
        curve = np.cumprod([1 + p for p in pnls])
        peaks = np.maximum.accumulate(curve)
        dds = (curve - peaks) / peaks
        max_dd = abs(dds.min()) if len(dds) > 0 else 0
        
        stops_count = sum(1 for t in trades if t['reason'] == 'stop')
        targets_count = len(trades) - stops_count
        
        return {
            "trades": len(trades),
            "win_rate": wr,
            "cum_return": cum_ret,
            "max_dd": max_dd,
            "profit_factor": sum(wins) / abs(sum([p for p in pnls if p < 0])) if any(p < 0 for p in pnls) else np.inf,
            "stops": stops_count,
            "targets": targets_count
        }
    return None

if __name__ == "__main__":
    df = get_price_data("SPY", "2004-01-01", "2026-11-20", {"timeframe": "D", "timeframe_multiplier": 1, "price_adjustment": "total_return"})
    
    for use_sma in [True, False]:
        for rsi_os in [20, 25, 30]:
            for exit_m in ["vwap", "rsi", "both"]:
                for atr_m in [1.0, 1.5, 2.0]:
                    res = test_refined_strategy(df, vwap_window=20, num_std=2.0, rsi_length=5, rsi_oversold=rsi_os, exit_mode=exit_m, atr_mult=atr_m, use_sma200=use_sma)
                    if res and res['trades'] >= 40:
                        print(f"SMA={use_sma} OS={rsi_os} Exit={exit_m} ATR={atr_m} -> Trades: {res['trades']}, WR: {res['win_rate']:.1%}, PF: {res['profit_factor']:.2f}, Ret: {res['cum_return']:.1%}, MaxDD: {res['max_dd']:.1%}")
