"""
Backtest simulation of VWAP + RSI Pay the Bills strategy on SPY.
"""
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.yahoo_service import get_price_data
from helpers.simulations import calculate_advanced_metrics

def compute_vwap_rsi_signals(df, vwap_window=20, num_std=2.0, rsi_length=7, rsi_oversold=25, rsi_exit=50, swing_bars=5, buffer=0.005, max_hold_bars=15):
    df = df.copy()
    
    # 1. VWAP + Bands
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
    pv = typical_price * df['Volume']
    rolling_pv = pv.rolling(window=vwap_window).sum()
    rolling_vol = df['Volume'].rolling(window=vwap_window).sum()
    vwap = rolling_pv / rolling_vol.replace(0, np.nan)
    
    diff_sq = (typical_price - vwap) ** 2
    weighted_diff_sq = (df['Volume'] * diff_sq).rolling(window=vwap_window).sum()
    vwap_std = np.sqrt(weighted_diff_sq / rolling_vol.replace(0, np.nan))
    lower_band = vwap - num_std * vwap_std
    
    # 2. RSI
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1/rsi_length, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/rsi_length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    
    df['VWAP'] = vwap
    df['LowerBand'] = lower_band
    df['RSI'] = rsi
    
    signals = pd.Series(0, index=df.index)
    in_pos = False
    stop_price = 0.0
    entry_bar = 0
    
    warmup = max(vwap_window, rsi_length, swing_bars) + 1
    
    for i in range(warmup, len(df)):
        c = df['Close'].iloc[i]
        l = df['Low'].iloc[i]
        r = df['RSI'].iloc[i]
        v = df['VWAP'].iloc[i]
        lb = df['LowerBand'].iloc[i]
        
        if pd.isna(v) or pd.isna(r) or pd.isna(lb):
            continue
            
        if in_pos:
            bars_held = i - entry_bar
            # Stop loss hit
            if l <= stop_price:
                signals.iloc[i] = -1
                in_pos = False
                continue
            # Profit target: mean reversion to VWAP or RSI neutral
            if c >= v or r >= rsi_exit:
                signals.iloc[i] = -1
                in_pos = False
                continue
            # Max hold time limit
            if bars_held >= max_hold_bars:
                signals.iloc[i] = -1
                in_pos = False
                continue
                
            signals.iloc[i] = 1
            continue
            
        # Entry condition
        if l <= lb and r <= rsi_oversold:
            in_pos = True
            entry_bar = i
            # Swing low stop
            recent_low = df['Low'].iloc[max(0, i - swing_bars):i + 1].min()
            stop_price = recent_low * (1.0 - buffer)
            signals.iloc[i] = 1
            
    df['Signal'] = signals
    return df

if __name__ == "__main__":
    df = get_price_data("SPY", "2004-01-01", "2026-11-20", {"timeframe": "D", "timeframe_multiplier": 1, "price_adjustment": "total_return"})
    
    for rsi_l in [5, 7, 10]:
        for rsi_os in [20, 25, 30]:
            for swing in [3, 5, 7]:
                for max_hold in [10, 15, 20]:
                    res = compute_vwap_rsi_signals(df, vwap_window=20, num_std=2.0, rsi_length=rsi_l, rsi_oversold=rsi_os, swing_bars=swing, max_hold_bars=max_hold)
                    entries = (res['Signal'] == 1) & (res['Signal'].shift(1) != 1)
                    exits = (res['Signal'] == -1)
                    n_trades = entries.sum()
                    if n_trades >= 50:
                        # Simple trade simulation on next open
                        trades_pnl = []
                        entry_price = 0
                        in_t = False
                        entry_idx = 0
                        for i in range(len(res)):
                            sig = res['Signal'].iloc[i]
                            prev_sig = res['Signal'].iloc[i-1] if i > 0 else 0
                            if not in_t and sig == 1 and prev_sig != 1:
                                if i + 1 < len(res):
                                    entry_price = res['Open'].iloc[i+1]
                                    in_t = True
                                    entry_idx = i + 1
                            elif in_t and sig == -1:
                                if i + 1 < len(res):
                                    exit_price = res['Open'].iloc[i+1]
                                    pnl = (exit_price - entry_price) / entry_price
                                    trades_pnl.append(pnl)
                                    in_t = False
                        if trades_pnl:
                            wins = [p for p in trades_pnl if p > 0]
                            wr = len(wins) / len(trades_pnl)
                            avg_trade = np.mean(trades_pnl)
                            total_pnl = np.prod([1 + p for p in trades_pnl]) - 1
                            print(f"RSI({rsi_l}, {rsi_os}) Swing={swing} MaxH={max_hold} -> Trades: {len(trades_pnl)}, WinRate: {wr:.1%}, AvgTrade: {avg_trade:.2%}, TotalComp: {total_pnl:.1%}")
