"""Fast targeted research script (<10s) for VWAP + RSI Extreme + Swing Stop."""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CONFIG
from services.services import get_data_service

CONFIG["data_provider"] = "yahoo"
START = CONFIG["start_date"]
END = CONFIG["end_date"]

ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB"]


def load_data(symbols):
    fetcher = get_data_service()
    return {s: fetcher(s, START, END, CONFIG) for s in symbols}


def precompute(df, vwap_mode, vwap_win, num_std, rsi_len):
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    l = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)
    tp = (h + l + c) / 3.0
    pv = tp * v

    if vwap_mode == "rolling":
        s_pv = pd.Series(pv)
        s_v = pd.Series(v)
        roll_pv = s_pv.rolling(vwap_win).sum()
        roll_vol = s_v.rolling(vwap_win).sum().replace(0, np.nan)
        vwap = (roll_pv / roll_vol).to_numpy()
        diff_sq = (tp - vwap) ** 2
        w_var = (pd.Series(v * diff_sq).rolling(vwap_win).sum() / roll_vol).to_numpy()
        std = np.sqrt(np.maximum(w_var, 0.0))
    else:
        # Anchored VWAP (monthly "M" or quarterly "Q")
        idx = df.index
        if vwap_mode == "monthly":
            grp = idx.to_period("M")
        else:
            grp = idx.to_period("Q")
        s_pv = pd.Series(pv, index=idx)
        s_v = pd.Series(v, index=idx)
        cum_pv = s_pv.groupby(grp).cumsum()
        cum_v = s_v.groupby(grp).cumsum().replace(0, np.nan)
        vwap_s = cum_pv / cum_v
        # Anchored volume-weighted std
        tp_s = pd.Series(tp, index=idx)
        cum_pv2 = (s_v * (tp_s ** 2)).groupby(grp).cumsum()
        var_s = (cum_pv2 / cum_v) - (vwap_s ** 2)
        vwap = vwap_s.to_numpy()
        std = np.sqrt(np.maximum(var_s.to_numpy(), 0.0))

    lb = vwap - num_std * std
    ub = vwap + num_std * std

    s_c = pd.Series(c)
    delta = s_c.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).to_numpy()

    s_h = pd.Series(h)
    s_l = pd.Series(l)
    tr = pd.concat([s_h - s_l, (s_h - s_c.shift(1)).abs(), (s_l - s_c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().to_numpy()
    sma200 = s_c.rolling(200).mean().to_numpy()

    return {
        "dates": df.index, "o": o, "h": h, "l": l, "c": c,
        "vwap": vwap, "lb": lb, "ub": ub, "rsi": rsi, "atr": atr, "sma200": sma200
    }


def sim_symbol(arr, rsi_os, rsi_ob, exit_mode, swing_bars, pad_type, pad_val, trend_filter, side_mode, max_hold):
    n = len(arr["c"])
    o, h, l, c = arr["o"], arr["h"], arr["l"], arr["c"]
    vwap, lb, ub, rsi, atr, sma200 = arr["vwap"], arr["lb"], arr["ub"], arr["rsi"], arr["atr"], arr["sma200"]
    dates = arr["dates"]

    trades = []
    in_pos = 0
    entry_idx = -1
    entry_px = 0.0
    stop_px = 0.0
    slip = 0.0005

    start_i = max(205, swing_bars + 1)
    for i in range(start_i, n - 1):
        ci, li, hi = c[i], l[i], h[i]
        vi, lbi, ubi, ri, ai, smai = vwap[i], lb[i], ub[i], rsi[i], atr[i], sma200[i]
        if np.isnan(vi) or np.isnan(lbi) or np.isnan(ri) or np.isnan(ai):
            continue

        if in_pos == 1:
            if stop_px > 0 and li <= stop_px:
                exit_px = min(o[i], stop_px) * (1.0 - slip)
                trades.append((dates[entry_idx], dates[i], (exit_px - entry_px) / entry_px, "L", "Stop"))
                in_pos = 0
                continue
            bars_held = i - entry_idx
            if exit_mode == "vwap":
                hit = ci >= vi
            elif exit_mode == "rsi60":
                hit = ri >= 60.0
            elif exit_mode == "rsi70":
                hit = ri >= 70.0
            elif exit_mode == "vwap_or_rsi70":
                hit = (ci >= vi) or (ri >= 70.0)
            else:
                hit = ci > h[i - 1]
            if hit or (max_hold and bars_held >= max_hold):
                exit_px = o[i + 1] * (1.0 - slip)
                trades.append((dates[entry_idx], dates[i + 1], (exit_px - entry_px) / entry_px, "L", "Target"))
                in_pos = 0
                continue

        elif in_pos == -1:
            if stop_px > 0 and hi >= stop_px:
                exit_px = max(o[i], stop_px) * (1.0 + slip)
                trades.append((dates[entry_idx], dates[i], (entry_px - exit_px) / entry_px, "S", "Stop"))
                in_pos = 0
                continue
            bars_held = i - entry_idx
            if exit_mode == "vwap":
                hit = ci <= vi
            elif exit_mode == "rsi60":
                hit = ri <= 40.0
            elif exit_mode == "rsi70":
                hit = ri <= 30.0
            elif exit_mode == "vwap_or_rsi70":
                hit = (ci <= vi) or (ri <= 30.0)
            else:
                hit = ci < l[i - 1]
            if hit or (max_hold and bars_held >= max_hold):
                exit_px = o[i + 1] * (1.0 + slip)
                trades.append((dates[entry_idx], dates[i + 1], (entry_px - exit_px) / entry_px, "S", "Target"))
                in_pos = 0
                continue

        if in_pos == 0:
            lt = (ci > smai) if trend_filter else True
            if lt and (li <= lbi) and (ri <= rsi_os):
                in_pos = 1
                entry_idx = i + 1
                entry_px = o[i + 1] * (1.0 + slip)
                swing_low = np.min(l[i - swing_bars + 1 : i + 1])
                if pad_type == "none":
                    stop_px = -1.0
                elif pad_type == "pct":
                    stop_px = swing_low * (1.0 - pad_val)
                else:
                    stop_px = swing_low - pad_val * ai
                continue

            if side_mode in ("both", "both_gated"):
                st = (ci < smai) if side_mode == "both_gated" else True
                if st and (hi >= ubi) and (ri >= rsi_ob):
                    in_pos = -1
                    entry_idx = i + 1
                    entry_px = o[i + 1] * (1.0 - slip)
                    swing_high = np.max(h[i - swing_bars + 1 : i + 1])
                    if pad_type == "none":
                        stop_px = -1.0
                    elif pad_type == "pct":
                        stop_px = swing_high * (1.0 + pad_val)
                    else:
                        stop_px = swing_high + pad_val * ai
                    continue
    return trades


def eval_portfolio(cache, data_dict, all_dates, alloc, params):
    vwap_mode, vwap_win, num_std, rsi_len, rsi_os, rsi_ob, exit_mode, swing_bars, pad_t, pad_v, tf, side_mode, max_hold = params
    all_trades = []
    for sym, df in data_dict.items():
        key = (sym, vwap_mode, vwap_win, num_std, rsi_len)
        if key not in cache:
            cache[key] = precompute(df, vwap_mode, vwap_win, num_std, rsi_len)
        for t in sim_symbol(cache[key], rsi_os, rsi_ob, exit_mode, swing_bars, pad_t, pad_v, tf, side_mode, max_hold):
            all_trades.append((sym, *t))

    if len(all_trades) < 30:
        return None
    all_trades.sort(key=lambda x: x[1])
    max_slots = max(1, int(round(1.0 / alloc)))

    equity = 100000.0
    active = []
    peak = equity
    max_dd = 0.0
    taken = []
    for sym, ent_dt, ex_dt, pnl, side, reason in all_trades:
        still = []
        for a_ex, a_amt, a_pnl in active:
            if a_ex <= ent_dt:
                equity += a_amt * a_pnl
                if equity > peak:
                    peak = equity
                max_dd = max(max_dd, (peak - equity) / peak)
            else:
                still.append((a_ex, a_amt, a_pnl))
        active = still
        if len(active) < max_slots:
            active.append((ex_dt, equity * alloc, pnl))
            taken.append((pnl, side, reason))
    for a_ex, a_amt, a_pnl in active:
        equity += a_amt * a_pnl
        if equity > peak:
            peak = equity
        max_dd = max(max_dd, (peak - equity) / peak)

    years = (all_dates[-1] - all_dates[0]).days / 365.25
    cagr = (equity / 100000.0) ** (1.0 / years) - 1.0
    pnls = np.array([x[0] for x in taken])
    wr = float(np.mean(pnls > 0))
    wins = pnls[pnls > 0].sum()
    losses = abs(pnls[pnls < 0].sum())
    pf = float(wins / losses) if losses > 0 else 999.0
    return {
        "trades": len(taken), "cagr": cagr, "tot": equity / 100000.0 - 1.0,
        "dd": max_dd, "wr": wr, "pf": pf,
        "longs": sum(1 for x in taken if x[1] == "L"),
        "shorts": sum(1 for x in taken if x[1] == "S"),
        "stops": sum(1 for x in taken if x[2] == "Stop"),
    }


if __name__ == "__main__":
    t0 = time.time()
    data = load_data(ETFS)
    all_dates = data["SPY"].index
    cache = {}

    # Focused grid (432 combinations)
    grid = []
    for v_mode, v_win in [("rolling", 20), ("monthly", 21), ("quarterly", 63)]:
        for n_std in [2.0, 2.5]:
            for r_len, r_os, r_ob in [(2, 15, 85), (5, 25, 75), (14, 30, 70)]:
                for ex in ["vwap", "rsi70", "prev_high"]:
                    for pad_t, pad_v in [("pct", 0.01), ("atr", 1.5)]:
                        for tf in [True, False]:
                            for s_mode in ["long", "both"]:
                                grid.append((v_mode, v_win, n_std, r_len, r_os, r_ob, ex, 5, pad_t, pad_v, tf, s_mode, 20))

    print(f"Testing {len(grid)} configs on SPY-only (alloc=1.0)...", flush=True)
    spy_only = {"SPY": data["SPY"]}
    spy_res = []
    for p in grid:
        r = eval_portfolio(cache, spy_only, all_dates, 1.0, p)
        if r:
            spy_res.append((r, p))
    spy_res.sort(key=lambda x: x[0]["cagr"], reverse=True)
    print(f"SPY valid configs: {len(spy_res)}. Top 10 by CAGR:", flush=True)
    for r, p in spy_res[:10]:
        print(f"  {p[:7] + p[8:12]} -> Tr={r['trades']}(L{r['longs']}/S{r['shorts']},Stp{r['stops']}) CAGR={r['cagr']:.2%} DD={r['dd']:.1%} WR={r['wr']:.1%} PF={r['pf']:.2f}", flush=True)

    print(f"\nTesting {len(grid)} configs on 13 ETFs (alloc=0.20)...", flush=True)
    etf_res = []
    for p in grid:
        r = eval_portfolio(cache, data, all_dates, 0.20, p)
        if r and r["trades"] >= 100:
            etf_res.append((r, p))
    # Sort by Calmar-like (CAGR / DD) for >=6% CAGR
    good_etf = [x for x in etf_res if x[0]["cagr"] >= 0.055 and x[0]["dd"] <= 0.25]
    good_etf.sort(key=lambda x: x[0]["cagr"] / (x[0]["dd"] + 0.01), reverse=True)
    print(f"ETF hits (>=5.5% CAGR, <=25% DD): {len(good_etf)} / {len(etf_res)}. Top 15:", flush=True)
    for r, p in good_etf[:15]:
        print(f"  {p[:7] + p[8:12]} -> Tr={r['trades']}(L{r['longs']}/S{r['shorts']},Stp{r['stops']}) CAGR={r['cagr']:.2%} DD={r['dd']:.1%} WR={r['wr']:.1%} PF={r['pf']:.2f}", flush=True)
    if not good_etf:
        etf_res.sort(key=lambda x: x[0]["cagr"], reverse=True)
        print("Top 10 ETF overall by CAGR:", flush=True)
        for r, p in etf_res[:10]:
            print(f"  {p[:7] + p[8:12]} -> Tr={r['trades']}(L{r['longs']}/S{r['shorts']},Stp{r['stops']}) CAGR={r['cagr']:.2%} DD={r['dd']:.1%} WR={r['wr']:.1%} PF={r['pf']:.2f}", flush=True)

    print(f"Completed in {time.time() - t0:.2f}s", flush=True)
