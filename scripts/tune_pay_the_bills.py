"""
Tune VWAP + RSI Mean Reversion parameters on SPY to achieve:
1) Annualized Return: 6% to 8% (beating cash by 1-2%/yr)
2) Max Drawdown: < 25% (well below SPY's 55.2%)
3) High Win Rate & Profit Factor
"""
import sys, os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.yahoo_service import get_price_data
from helpers.indicators import calculate_atr

df = get_price_data("SPY", "2004-01-01", "2026-11-24", {"timeframe": "D", "timeframe_multiplier": 1, "price_adjustment": "total_return"})

# Calculate indicators once
tp = (df['High'] + df['Low'] + df['Close']) / 3.0
pv = tp * df['Volume']

def test_config(vwap_win, num_std, rsi_len, rsi_os, exit_type, swing_bars, atr_cushion, sma_filter):
    rolling_pv = pv.rolling(window=vwap_win).sum()
    rolling_vol = df['Volume'].rolling(window=vwap_win).sum()
    vwap = rolling_pv / rolling_vol.replace(0, np.nan)
    
    diff_sq = (tp - vwap) ** 2
    weighted_diff_sq = (df['Volume'] * diff_sq).rolling(window=vwap_win).sum()
    vwap_std = np.sqrt(weighted_diff_sq / rolling_vol.replace(0, np.nan))
    lower_band = vwap - num_std * vwap_std
    upper_band = vwap + num_std * vwap_std
    
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1.0/rsi_len, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1.0/rsi_len, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    
    # ATR
    h_l = df['High'] - df['Low']
    h_pc = (df['High'] - df['Close'].shift(1)).abs()
    l_pc = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean()
    
    sma200 = df['Close'].rolling(window=200).mean()
    
    # Simulate
    in_pos = False
    entry_price = 0.0
    stop_price = 0.0
    entry_idx = 0
    trades = []
    
    # Slippage and commission
    slip = 0.0005
    comm = 0.002
    
    for i in range(200, len(df)):
        c = df['Close'].iloc[i]
        l = df['Low'].iloc[i]
        h = df['High'].iloc[i]
        o_next = df['Open'].iloc[i+1] if i + 1 < len(df) else c
        v = vwap.iloc[i]
        lb = lower_band.iloc[i]
        ub = upper_band.iloc[i]
        r = rsi.iloc[i]
        a = atr.iloc[i]
        
        if pd.isna(v) or pd.isna(lb) or pd.isna(r) or pd.isna(a):
            continue
            
        if in_pos:
            bars_held = i - entry_idx
            # Check exit
            stopped = (l <= stop_price)
            if exit_type == "vwap":
                target = (c >= v)
            elif exit_type == "rsi50":
                target = (r >= 50)
            elif exit_type == "rsi60":
                target = (r >= 60)
            elif exit_type == "vwap_or_rsi":
                target = (c >= v or r >= 65)
            elif exit_type == "upper_band":
                target = (c >= ub or r >= 70)
                
            time_exit = (bars_held >= 20)
            
            if stopped or target or time_exit:
                # Fill at next open with slippage
                exit_price = o_next * (1.0 - slip)
                pnl = (exit_price - entry_price) / entry_price
                trades.append(pnl)
                in_pos = False
                continue
                
        # Check entry
        trend_ok = (c > sma200.iloc[i]) if sma_filter else True
        if trend_ok and (l <= lb) and (r <= rsi_os):
            in_pos = True
            entry_price = o_next * (1.0 + slip)
            entry_idx = i
            recent_low = df['Low'].iloc[i-swing_bars:i+1].min()
            stop_price = recent_low - (a * atr_cushion)
            
    if len(trades) >= 30:
        pnls = np.array(trades)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        wr = len(wins) / len(pnls)
        pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else 999.0
        
        # Compound curve with 100% allocation
        eq = np.cumprod(1.0 + pnls)
        total_ret = eq[-1] - 1.0
        peaks = np.maximum.accumulate(eq)
        dds = (eq - peaks) / peaks
        max_dd = abs(dds.min())
        
        # Annualized return
        years = 22.8
        ann_ret = (eq[-1]) ** (1.0 / years) - 1.0
        
        return {
            "trades": len(trades),
            "wr": wr,
            "pf": pf,
            "total_ret": total_ret,
            "ann_ret": ann_ret,
            "max_dd": max_dd
        }
    return None

results = []
for vwap_w in [20, 50]:
    for num_std in [1.5, 2.0, 2.5]:
        for rsi_l in [3, 5, 7, 14]:
            for rsi_os in [25, 30, 35]:
                for exit_t in ["vwap", "rsi50", "rsi60", "vwap_or_rsi", "upper_band"]:
                    for swing in [3, 5]:
                        for atr_c in [1.0, 1.5, 2.0]:
                            for sma_f in [True, False]:
                                r = test_config(vwap_w, num_std, rsi_l, rsi_os, exit_t, swing, atr_c, sma_f)
                                if r and r['trades'] >= 50 and r['ann_ret'] >= 0.05 and r['max_dd'] <= 0.25:
                                    results.append((r, (vwap_w, num_std, rsi_l, rsi_os, exit_t, swing, atr_c, sma_f)))

print(f"Total passing configurations: {len(results)}")
# Sort by Calmar-like metric (ann_ret / max_dd)
results.sort(key=lambda x: x[0]['ann_ret'] / (x[0]['max_dd'] + 0.01), reverse=True)
for r, params in results[:15]:
    vwap_w, num_std, rsi_l, rsi_os, exit_t, swing, atr_c, sma_f = params
    print(f"Params: VWAP={vwap_w} std={num_std} RSI({rsi_l})<={rsi_os} Exit={exit_t} Swing={swing} ATR={atr_c} SMA={sma_f} "
          f"-> Trades={r['trades']}, WR={r['wr']:.1%}, PF={r['pf']:.2f}, AnnRet={r['ann_ret']:.2%}, TotalRet={r['total_ret']:.1%}, MaxDD={r['max_dd']:.1%}")
