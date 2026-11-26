"""
Test script to explore VWAP + RSI Mean Reversion with Swing Low Stop on SPY.
"""
import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.yahoo_service import get_price_data
from config import CONFIG
from helpers.indicators import calculate_rsi

def compute_vwap_bands(df, window=20, num_std=2.0):
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3.0
    pv = typical_price * df['Volume']
    
    rolling_pv = pv.rolling(window=window).sum()
    rolling_vol = df['Volume'].rolling(window=window).sum()
    vwap = rolling_pv / rolling_vol.replace(0, np.nan)
    
    # Volume-weighted standard deviation
    diff_sq = (typical_price - vwap) ** 2
    weighted_diff_sq = (df['Volume'] * diff_sq).rolling(window=window).sum()
    vwap_std = np.sqrt(weighted_diff_sq / rolling_vol.replace(0, np.nan))
    
    upper_band = vwap + num_std * vwap_std
    lower_band = vwap - num_std * vwap_std
    
    return vwap, upper_band, lower_band

def run_vwap_rsi_strategy(df, vwap_window=20, num_std=2.0, rsi_window=14, rsi_oversold=30, swing_bars=5, long_only=True):
    df = df.copy()
    vwap, upper_band, lower_band = compute_vwap_bands(df, window=vwap_window, num_std=num_std)
    df['VWAP'] = vwap
    df['UpperBand'] = upper_band
    df['LowerBand'] = lower_band
    
    # Calculate RSI
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1/rsi_window, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/rsi_window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    signals = pd.Series(0, index=df.index)
    in_pos = False
    pos_type = 0 # 1 for long, -1 for short
    stop_price = 0.0
    
    warmup = max(vwap_window, rsi_window, swing_bars) + 1
    
    for i in range(warmup, len(df)):
        c = df['Close'].iloc[i]
        l = df['Low'].iloc[i]
        h = df['High'].iloc[i]
        r = df['RSI'].iloc[i]
        v = df['VWAP'].iloc[i]
        lb = df['LowerBand'].iloc[i]
        ub = df['UpperBand'].iloc[i]
        
        if pd.isna(v) or pd.isna(r) or pd.isna(lb):
            continue
            
        if in_pos:
            if pos_type == 1:
                # Stop loss hit
                if l <= stop_price:
                    signals.iloc[i] = -1
                    in_pos = False
                    pos_type = 0
                    continue
                # Profit target reached (mean reversion to VWAP or RSI > 50)
                if c >= v or r >= 50:
                    signals.iloc[i] = -1
                    in_pos = False
                    pos_type = 0
                    continue
                signals.iloc[i] = 1
                continue
            elif pos_type == -1:
                if h >= stop_price:
                    signals.iloc[i] = 1 # Cover
                    in_pos = False
                    pos_type = 0
                    continue
                if c <= v or r <= 50:
                    signals.iloc[i] = 1 # Cover
                    in_pos = False
                    pos_type = 0
                    continue
                signals.iloc[i] = -2 # Short hold
                continue
                
        # Check Entry
        # Long entry: price at/below lower band AND RSI oversold
        if c <= lb and r <= rsi_oversold:
            in_pos = True
            pos_type = 1
            # Stop loss at recent swing low of last swing_bars
            stop_price = df['Low'].iloc[i-swing_bars:i+1].min() * 0.995 # 0.5% buffer
            signals.iloc[i] = 1
            continue
            
        if not long_only:
            # Short entry: price at/above upper band AND RSI overbought
            if c >= ub and r >= (100 - rsi_oversold):
                in_pos = True
                pos_type = -1
                stop_price = df['High'].iloc[i-swing_bars:i+1].max() * 1.005
                signals.iloc[i] = -2
                continue
                
    df['Signal'] = signals
    return df

if __name__ == "__main__":
    df = get_price_data("SPY", "2004-01-01", "2026-11-20", {"timeframe": "D", "timeframe_multiplier": 1, "price_adjustment": "total_return"})
    print(f"Data loaded: {len(df)} bars")
    
    for num_std in [2.0, 2.5, 3.0]:
        for rsi_os in [25, 30, 35]:
            for vwap_win in [20, 50]:
                for swing in [3, 5, 10]:
                    res = run_vwap_rsi_strategy(df, vwap_window=vwap_win, num_std=num_std, rsi_oversold=rsi_os, swing_bars=swing, long_only=True)
                    long_entries = (res['Signal'] == 1) & (res['Signal'].shift(1) != 1)
                    num_trades = long_entries.sum()
                    print(f"vwap_win={vwap_win}, num_std={num_std}, rsi_os={rsi_os}, swing={swing} -> {num_trades} trades")
