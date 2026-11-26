"""Ultra-fast (<15s) focused evaluation printing each configuration live."""
import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CONFIG
from services.services import get_data_service

CONFIG["data_provider"] = "yahoo"
START = CONFIG["start_date"]
END = CONFIG["end_date"]

ETFS_18 = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB", "TLT", "IEF", "GLD", "IYR", "IBB"]


def load_data(symbols):
    fetcher = get_data_service()
    out = {}
    for s in symbols:
        df = fetcher(s, START, END, CONFIG)
        if df is not None and len(df) > 250:
            out[s] = df
    return out


def precompute(df, vwap_mode, vwap_win, num_std, rsi_len):
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    l = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)
    tp = (h + l + c) / 3.0
    pv = tp * v

    if vwap_mode == "rolling":
        roll_pv = pd.Series(pv).rolling(vwap_win).sum()
        roll_vol = pd.Series(v).rolling(vwap_win).sum().replace(0, np.nan)
        vwap = (roll_pv / roll_vol).to_numpy()
        w_var = (pd.Series(v * (tp - vwap) ** 2).rolling(vwap_win).sum() / roll_vol).to_numpy()
        std = np.sqrt(np.maximum(w_var, 0.0))
    else:
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        grp = idx.to_period("M" if vwap_mode == "monthly" else "Q")
        s_pv = pd.Series(pv, index=idx)
        s_v = pd.Series(v, index=idx)
        cum_pv = s_pv.groupby(grp).cumsum()
        cum_v = s_v.groupby(grp).cumsum().replace(0, np.nan)
        vwap_s = cum_pv / cum_v
        cum_pv2 = (s_v * (pd.Series(tp, index=idx) ** 2)).groupby(grp).cumsum()
        var_s = (cum_pv2 / cum_v) - (vwap_s ** 2)
        vwap = vwap_s.to_numpy()
        std = np.sqrt(np.maximum(var_s.to_numpy(), 0.0))

    lb = vwap - num_std * std
    ub1 = vwap + 1.0 * std
    ub2 = vwap + num_std * std

    s_c = pd.Series(c)
    delta = s_c.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    rsi = (100.0 - 100.0 / (1.0 + gain / loss.replace(0, np.nan))).to_numpy()

    s_h, s_l = pd.Series(h), pd.Series(l)
    tr = pd.concat([s_h - s_l, (s_h - s_c.shift(1)).abs(), (s_l - s_c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().to_numpy()
    sma200 = s_c.rolling(200).mean().to_numpy()

    return {
        "dates": df.index, "o": o, "h": h, "l": l, "c": c,
        "vwap": vwap, "lb": lb, "ub1": ub1, "ub2": ub2, "rsi": rsi, "atr": atr, "sma200": sma200
    }


def sim(arr, rsi_os, exit_mode, swing_bars, stop_mode, trend_mode, bounce, max_hold):
    n = len(arr["c"])
    o, h, l, c = arr["o"], arr["h"], arr["l"], arr["c"]
    vwap, lb, ub1, ub2, rsi, atr, sma200 = arr["vwap"], arr["lb"], arr["ub1"], arr["ub2"], arr["rsi"], arr["atr"], arr["sma200"]
    dates = arr["dates"]

    trades = []
    in_pos = False
    entry_idx = -1
    entry_px = 0.0
    stop_px = 0.0
    slip = 0.0005

    start_i = max(205, swing_bars + 2)
    for i in range(start_i, n - 1):
        ci, li, oi = c[i], l[i], o[i]
        vi, lbi, ub1i, ub2i, ri, ai, smai = vwap[i], lb[i], ub1[i], ub2[i], rsi[i], atr[i], sma200[i]
        if np.isnan(vi) or np.isnan(lbi) or np.isnan(ri) or np.isnan(ai):
            continue

        if in_pos:
            if stop_mode == "wick_atr" and li <= stop_px:
                ep = min(oi, stop_px) * (1.0 - slip)
                trades.append((dates[entry_idx], dates[i], (ep - entry_px) / entry_px, "Stop"))
                in_pos = False
                continue
            elif stop_mode == "close_swing" and ci < stop_px:
                ep = o[i + 1] * (1.0 - slip)
                trades.append((dates[entry_idx], dates[i + 1], (ep - entry_px) / entry_px, "Stop"))
                in_pos = False
                continue

            bars_held = i - entry_idx
            if exit_mode == "vwap":
                hit = ci >= vi
            elif exit_mode == "ub1":
                hit = ci >= ub1i
            elif exit_mode == "ub1_or_rsi75":
                hit = (ci >= ub1i) or (ri >= 75.0)
            elif exit_mode == "rsi70":
                hit = ri >= 70.0
            else:
                hit = ci >= ub2i

            if hit or (max_hold and bars_held >= max_hold):
                ep = o[i + 1] * (1.0 - slip)
                trades.append((dates[entry_idx], dates[i + 1], (ep - entry_px) / entry_px, "Target"))
                in_pos = False
                continue

        if not in_pos:
            trend_ok = (ci > smai) if trend_mode else True
            if not trend_ok:
                continue
            cond = (li <= lbi) and (ri <= rsi_os)
            if bounce:
                cond = cond and (ci > oi or ci > c[i - 1])
            if cond:
                in_pos = True
                entry_idx = i + 1
                entry_px = o[i + 1] * (1.0 + slip)
                swing_low = np.min(l[i - swing_bars + 1 : i + 1])
                stop_px = swing_low if stop_mode == "close_swing" else (swing_low - 2.0 * ai)
    return trades


def eval_book(cache, data, all_dates, alloc, p):
    v_mode, v_win, n_std, r_len, r_os, ex, sw_b, s_mode, t_mode, bounce, m_hold = p
    all_trades = []
    for sym, df in data.items():
        key = (id(data), sym, v_mode, v_win, n_std, r_len)
        if key not in cache:
            cache[key] = precompute(df, v_mode, v_win, n_std, r_len)
        for t in sim(cache[key], r_os, ex, sw_b, s_mode, t_mode, bounce, m_hold):
            all_trades.append((sym, *t))

    if len(all_trades) < 40:
        return None
    all_trades.sort(key=lambda x: x[1])
    max_slots = max(1, int(round(1.0 / alloc)))

    equity = 100000.0
    active = []
    peak = equity
    max_dd = 0.0
    taken = []
    for sym, ent_dt, ex_dt, pnl, reason in all_trades:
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
            taken.append((pnl, reason))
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
    return {"trades": len(taken), "cagr": cagr, "tot": equity / 100000.0 - 1.0, "dd": max_dd, "wr": wr, "pf": pf, "stops": sum(1 for x in taken if x[1] == "Stop")}


if __name__ == "__main__":
    t0 = time.time()
    data18 = load_data(ETFS_18)
    with open("tickers_to_scan/dow-jones-industrial-average.json") as f:
        dow30 = json.load(f)
    data_dow = load_data(dow30)
    print(f"Loaded 18 ETFs and {len(data_dow)} Dow stocks in {time.time()-t0:.1f}s", flush=True)
    all_dates = data18["SPY"].index
    cache = {}

    tests = [
        # (v_mode, v_win, n_std, r_len, r_os, ex, sw_b, s_mode, t_mode, bounce, m_hold)
        ("monthly", 21, 2.0, 2, 15, "vwap", 5, "close_swing", True, False, 20),
        ("monthly", 21, 2.0, 2, 15, "ub1", 5, "close_swing", True, False, 25),
        ("monthly", 21, 2.0, 2, 15, "ub1_or_rsi75", 5, "close_swing", True, False, 25),
        ("monthly", 21, 2.0, 2, 15, "ub1_or_rsi75", 5, "wick_atr", True, False, 25),
        ("monthly", 21, 2.0, 5, 25, "ub1_or_rsi75", 5, "close_swing", True, False, 25),
        ("monthly", 21, 2.0, 5, 25, "ub1_or_rsi75", 5, "close_swing", False, False, 25),
        ("monthly", 21, 2.0, 5, 30, "ub1", 5, "close_swing", True, False, 30),
        ("monthly", 21, 2.0, 7, 30, "ub1_or_rsi75", 5, "close_swing", True, False, 30),
        ("monthly", 21, 2.0, 5, 25, "ub1_or_rsi75", 5, "close_swing", True, True, 25),
        ("quarterly", 63, 2.0, 5, 25, "vwap", 5, "close_swing", True, False, 30),
        ("quarterly", 63, 2.0, 5, 25, "ub1_or_rsi75", 5, "close_swing", True, False, 30),
        ("quarterly", 63, 2.0, 5, 30, "ub1", 5, "close_swing", False, False, 30),
        ("rolling", 20, 2.0, 5, 25, "ub1_or_rsi75", 5, "close_swing", True, False, 25),
        ("rolling", 20, 2.0, 2, 15, "ub1_or_rsi75", 5, "close_swing", True, False, 25),
        ("rolling", 20, 2.0, 5, 30, "ub1_or_rsi75", 5, "wick_atr", True, False, 25),
        ("monthly", 21, 2.5, 5, 30, "ub1_or_rsi75", 5, "close_swing", True, False, 30),
    ]

    for label, dset, alloc in [("18 ETFs (alloc=0.25)", data18, 0.25), ("18 ETFs (alloc=0.33)", data18, 0.33), ("Dow 30 (alloc=0.10)", data_dow, 0.10), ("Dow 30 (alloc=0.20)", data_dow, 0.20)]:
        print(f"\n=== {label} ===", flush=True)
        for p in tests:
            r = eval_book(cache, dset, all_dates, alloc, p)
            if r:
                print(f"  {p[:6]+p[7:10]} -> Tr={r['trades']}(Stp{r['stops']}) CAGR={r['cagr']:.2%} Tot={r['tot']:.0%} DD={r['dd']:.1%} WR={r['wr']:.1%} PF={r['pf']:.2f}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
