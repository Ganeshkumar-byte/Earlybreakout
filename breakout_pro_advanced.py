"""
Indian Market Breakout Pro — Advanced Edition
NSE F&O equity-underlying scanner for early + confirmed intraday and swing setups.

Run:
  pip install -r requirements.txt
  streamlit run breakout_pro_advanced.py

Yahoo Finance is a convenience/testing feed, NOT guaranteed real-time.
For production live alerts, connect a licensed broker/exchange feed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

IST = ZoneInfo("Asia/Kolkata")
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}

# Fallback only, used if NSE's public index endpoint is unavailable.
FNO_FALLBACK = sorted(set("""
RELIANCE HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK BAJFINANCE BAJAJFINSV
SHRIRAMFIN CHOLAFIN TCS INFY HCLTECH WIPRO TECHM LT BEL HAL TRENT TITAN
MARUTI M&M TATAMOTORS EICHERMOT TVSMOTOR BHARTIARTL ITC HINDUNILVR ASIANPAINT
SUNPHARMA CIPLA DRREDDY APOLLOHOSP NTPC POWERGRID ONGC COALINDIA TATASTEEL
JSWSTEEL HINDALCO VEDL ADANIENT ADANIPORTS DLF INDIGO IRCTC PFC RECLTD IOC
BPCL CANBK PNB BANKBARODA INDUSINDBK IDFCFIRSTB FEDERALBNK POLYCAB ABB SIEMENS
BHEL CUMMINSIND PIDILITIND DIXON VOLTAS HAVELLS DMART NAUKRI ZYDUSLIFE
TORNTPHARM LTIM PERSISTENT MPHASIS OFSS MFSL MUTHOOTFIN LTF MANAPPURAM
AUROPHARMA LUPIN BIOCON GRANULES GLENMARK GODREJCP DABUR BRITANNIA
TATACONSUM NESTLEIND ULTRACEMCO GRASIM AMBUJACEM SHREECEM CONCOR
INDUSTOWER IDEA ZOMATO ETERNAL JIOFIN MAXHEALTH SBILIFE HDFCLIFE
""".split()))

st.set_page_config(page_title="Indian Market Breakout Pro", page_icon="📈", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fno_universe() -> Tuple[List[str], str]:
    try:
        sess = requests.Session()
        sess.headers.update(NSE_HEADERS)
        sess.get("https://www.nseindia.com", timeout=8)
        url = "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O"
        payload = sess.get(url, timeout=12).json()
        symbols = sorted({
            str(row.get("symbol", "")).strip().upper()
            for row in payload.get("data", [])
            if row.get("symbol") and not str(row.get("symbol")).startswith("NIFTY")
        })
        if len(symbols) >= 80:
            return symbols, "NSE F&O constituents endpoint"
    except Exception:
        pass
    return FNO_FALLBACK, "Built-in fallback list (NSE endpoint unavailable)"


@st.cache_data(ttl=60, show_spinner=False)
def download_intraday(symbols: Tuple[str, ...]) -> pd.DataFrame:
    tickers = [s + ".NS" for s in symbols]
    return yf.download(
        tickers, period="5d", interval="5m", group_by="ticker",
        auto_adjust=True, progress=False, threads=True, prepost=False
    )


@st.cache_data(ttl=900, show_spinner=False)
def download_daily(symbols: Tuple[str, ...]) -> pd.DataFrame:
    tickers = [s + ".NS" for s in symbols]
    return yf.download(
        tickers, period="2y", interval="1d", group_by="ticker",
        auto_adjust=True, progress=False, threads=True
    )


@st.cache_data(ttl=180, show_spinner=False)
def download_index_intraday() -> pd.DataFrame:
    return yf.download("^NSEI", period="5d", interval="5m", auto_adjust=True,
                       progress=False, threads=False)


@st.cache_data(ttl=900, show_spinner=False)
def download_index_daily() -> pd.DataFrame:
    return yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True,
                       progress=False, threads=False)


def get_symbol_frame(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    ticker = symbol + ".NS"
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker in raw.columns.get_level_values(0):
                d = raw[ticker].copy()
            elif ticker in raw.columns.get_level_values(-1):
                d = raw.xs(ticker, axis=1, level=-1).copy()
            else:
                return pd.DataFrame()
        else:
            d = raw.copy()
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if not set(cols).issubset(d.columns):
            return pd.DataFrame()
        d = d[cols].dropna(subset=["High", "Low", "Close"]).sort_index()
        d = d[~d.index.duplicated(keep="last")]
        return d
    except Exception:
        return pd.DataFrame()


def index_close(raw: pd.DataFrame) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(dtype=float)
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            c = raw.xs("^NSEI", axis=1, level=0)["Close"]
        else:
            c = raw["Close"]
        return c.dropna()
    except Exception:
        return pd.Series(dtype=float)


def calc_rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    up = delta.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def lin_score(v: float, lo: float, hi: float) -> float:
    if not np.isfinite(v) or hi <= lo:
        return 0.0
    return float(np.clip((v - lo) / (hi - lo), 0, 1))


def score_setup(
    close: float, resistance: float, atr: float, volume_x: float,
    trend_ok: bool, base_atr: float, rs_pct: float, rsi: float,
    turnover_cr: float, range_pos: float, max_extension: float,
    min_turnover: float
) -> Tuple[float, Dict[str, float]]:
    dist_pct = (close / resistance - 1) * 100
    ext_atr = (close - resistance) / atr if atr > 0 else np.nan

    # Resistance: full credit close to/just through the level; penalise chasing.
    if dist_pct <= 0:
        resistance_score = lin_score(dist_pct, -4.0, 0.0)
    else:
        resistance_score = max(0.0, 1.0 - lin_score(ext_atr, 0.0, max_extension * 1.5))

    volume_score = lin_score(volume_x, 0.75, 2.5)
    base_score = 1.0 - lin_score(base_atr, 3.0, 16.0)
    relative_score = lin_score(rs_pct, -3.0, 8.0)
    momentum_score = max(0.0, 1.0 - abs(rsi - 62.0) / 40.0) if np.isfinite(rsi) else 0.0
    liquidity_score = lin_score(turnover_cr, min_turnover, min_turnover * 6 + 1)
    close_strength = lin_score(range_pos, 0.40, 0.95)
    trend_score = 1.0 if trend_ok else 0.25

    # Risk/reward quality: penalise excessive extension and weak candle close.
    risk_pct = (2.0 * atr / close) * 100 if close > 0 else 100
    risk_score = np.clip(1 - max(ext_atr, 0) / max(max_extension * 1.5, 0.1), 0, 1)
    risk_score *= lin_score(5.0 - risk_pct, 0.0, 4.0)
    risk_score = 0.75 * risk_score + 0.25 * close_strength

    parts = {
        "Resistance / breakout quality": 20 * resistance_score,
        "Volume expansion": 15 * volume_score,
        "Trend strength": 15 * trend_score,
        "Base tightness": 15 * base_score,
        "Relative strength vs NIFTY": 10 * relative_score,
        "Momentum (RSI)": 5 * momentum_score,
        "Risk / reward quality": 10 * risk_score,
        "Liquidity": 10 * liquidity_score,
    }
    return round(sum(parts.values()), 1), {k: round(v, 1) for k, v in parts.items()}


def prepare_daily(d: pd.DataFrame, bench: pd.Series, cfg: Dict, symbol: str) -> Optional[Dict]:
    if len(d) < 210:
        return None
    x = d.copy()
    pc = x.Close.shift(1)
    tr = pd.concat([x.High-x.Low, (x.High-pc).abs(), (x.Low-pc).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["res"] = x.High.rolling(cfg["swing_lookback"]).max().shift(1)
    x["vol_avg"] = x.Volume.rolling(20).mean().shift(1)
    x["volx"] = x.Volume / x.vol_avg.replace(0, np.nan)
    x["turn_cr"] = (x.Close * x.Volume).rolling(20).mean() / 1e7
    x["rsi"] = calc_rsi(x.Close)
    x["ema20"] = x.Close.ewm(span=20, adjust=False).mean()
    x["sma50"] = x.Close.rolling(50).mean()
    x["sma200"] = x.Close.rolling(200).mean()
    x["base"] = (x.High.rolling(10).max().shift(1) -
                 x.Low.rolling(10).min().shift(1)) / x.atr
    x["range_pos"] = (x.Close-x.Low) / (x.High-x.Low).replace(0, np.nan)
    b = bench.reindex(x.index).ffill()
    x["rs"] = (x.Close.pct_change(20) - b.pct_change(20)) * 100
    r = x.iloc[-1]
    needed = ["atr", "res", "volx", "turn_cr", "rsi", "sma50", "sma200", "base", "range_pos", "rs"]
    if not np.isfinite([r.get(k, np.nan) for k in needed]).all() or r.res <= 0:
        return None
    close, level, atr = float(r.Close), float(r.res), float(r.atr)
    trend = close > r.sma50 and r.sma50 > r.sma200 and r.sma50 > x.sma50.iloc[-11]
    score, parts = score_setup(close, level, atr, float(r.volx), trend, float(r.base),
                               float(r.rs), float(r.rsi), float(r.turn_cr),
                               float(r.range_pos), cfg["max_extension"], cfg["min_turnover"])
    ext = (close-level)/atr
    dist = (close/level-1)*100
    early = (-cfg["early_swing_pct"] <= dist <= cfg["early_above_pct"] and
             float(r.base) <= cfg["max_base_atr"] and trend and
             (float(r.volx) >= cfg["early_vol"] or float(r.rs) > 0))
    broke = close > level
    confirmed = broke and float(r.volx) >= cfg["swing_breakout_vol"] and float(r.range_pos) >= 0.65 and ext <= cfg["max_extension"]
    status = "CONFIRMED BREAKOUT" if confirmed else (
        "BREAKOUT — WAIT FOR CONFIRMATION" if broke else
        "EARLY BREAKOUT" if early else "WATCHLIST"
    )
    stop = close - cfg["stop_atr"]*atr
    target = close + cfg["target_r"]*cfg["stop_atr"]*atr
    return {
        "Symbol": symbol, "Timeframe": "Swing (1D)", "Status": status,
        "Match score": score, "Last price": round(close, 2),
        "Resistance": round(level, 2), "Distance %": round(dist, 2),
        "Volume x avg": round(float(r.volx), 2), "RSI": round(float(r.rsi), 1),
        "RS vs NIFTY %": round(float(r.rs), 2), "Base ATR": round(float(r.base), 2),
        "Extension ATR": round(float(ext), 2), "Turnover ₹cr": round(float(r.turn_cr), 2),
        "Stop (ATR)": round(stop, 2), "Target": round(target, 2),
        **parts
    }


def resample_ohlcv(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    if d.empty:
        return d
    # Keep exchange-local time if timezone-aware; use right-closed bars.
    return d.resample(rule, origin="start_day", offset="15min", label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna(subset=["Open", "High", "Low", "Close"])


def prepare_intraday(d: pd.DataFrame, bench: pd.Series, cfg: Dict,
                     symbol: str, timeframe: str) -> Optional[Dict]:
    if d.empty:
        return None
    rule = "5min" if timeframe == "5m" else "15min"
    x = resample_ohlcv(d, rule)
    lookback = cfg["intra_lookback"]
    if len(x) < max(lookback + 25, 45):
        return None
    # Score and signal only on completed bars; discard latest bar while it may be forming.
    now = datetime.now(IST)
    if len(x) > 1:
        x = x.iloc[:-1]
    if len(x) < lookback + 25:
        return None
    pc = x.Close.shift(1)
    tr = pd.concat([x.High-x.Low, (x.High-pc).abs(), (x.Low-pc).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["res"] = x.High.rolling(lookback).max().shift(1)
    x["vol_avg"] = x.Volume.rolling(20).mean().shift(1)
    x["volx"] = x.Volume / x.vol_avg.replace(0, np.nan)
    x["rsi"] = calc_rsi(x.Close)
    x["ema20"] = x.Close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.Close.ewm(span=50, adjust=False).mean()
    x["base"] = (x.High.rolling(10).max().shift(1) -
                 x.Low.rolling(10).min().shift(1)) / x.atr
    x["range_pos"] = (x.Close-x.Low)/(x.High-x.Low).replace(0, np.nan)
    b = bench.reindex(x.index).ffill()
    x["rs"] = (x.Close.pct_change(20)-b.pct_change(20))*100
    r = x.iloc[-1]
    needed = ["atr", "res", "volx", "rsi", "ema20", "ema50", "base", "range_pos", "rs"]
    if not np.isfinite([r.get(k, np.nan) for k in needed]).all() or r.res <= 0:
        return None
    close, level, atr = float(r.Close), float(r.res), float(r.atr)
    # Intraday turnover estimate based on the last completed bar; scaled to daily is intentionally omitted.
    turnover = float((x.Close*x.Volume).tail(20).mean()/1e7)
    trend = close > r.ema20 and r.ema20 > r.ema50
    score, parts = score_setup(close, level, atr, float(r.volx), trend, float(r.base),
                               float(r.rs), float(r.rsi), turnover, float(r.range_pos),
                               cfg["max_extension"], cfg["min_turnover"]*0.15)
    ext = (close-level)/atr
    dist = (close/level-1)*100
    early = (-cfg["early_intra_pct"] <= dist <= cfg["early_above_pct"] and
             float(r.base) <= cfg["max_base_atr"] and trend and
             (float(r.volx) >= cfg["early_vol"] or float(r.rs) > 0))
    broke = close > level
    confirmed = broke and float(r.volx) >= cfg["intra_breakout_vol"] and float(r.range_pos) >= 0.65 and ext <= cfg["max_extension"]
    status = "CONFIRMED BREAKOUT" if confirmed else (
        "BREAKOUT — WAIT FOR CONFIRMATION" if broke else
        "EARLY BREAKOUT" if early else "WATCHLIST"
    )
    stop = close - cfg["intra_stop_atr"]*atr
    target = close + cfg["target_r"]*cfg["intra_stop_atr"]*atr
    return {
        "Symbol": symbol, "Timeframe": timeframe, "Status": status,
        "Match score": score, "Last price": round(close, 2),
        "Resistance": round(level, 2), "Distance %": round(dist, 2),
        "Volume x avg": round(float(r.volx), 2), "RSI": round(float(r.rsi), 1),
        "RS vs NIFTY %": round(float(r.rs), 2), "Base ATR": round(float(r.base), 2),
        "Extension ATR": round(float(ext), 2), "Turnover ₹cr": round(turnover, 2),
        "Stop (ATR)": round(stop, 2), "Target": round(target, 2),
        **parts
    }


def send_telegram(token: str, chat_id: str, message: str) -> Tuple[bool, str]:
    if not token or not chat_id:
        return False, "Telegram bot token and chat ID are required."
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=12
        )
        response.raise_for_status()
        data = response.json()
        if data.get("ok"):
            return True, "Telegram alert sent."
        return False, str(data)
    except Exception as exc:
        return False, str(exc)


def format_alerts(df: pd.DataFrame, min_score: float) -> str:
    picks = df[(df["Match score"] >= min_score) &
               (df.Status != "WATCHLIST")].head(25)
    if picks.empty:
        return "No qualifying breakout signals at this score threshold."
    lines = ["INDIAN MARKET BREAKOUT ALERTS"]
    for _, r in picks.iterrows():
        lines.append(
            f'{r["Symbol"]} | {r["Timeframe"]} | {r["Status"]} | '
            f'Score {r["Match score"]}/100 | Price {r["Last price"]} | '
            f'Resistance {r["Resistance"]} | Stop {r["Stop (ATR)"]} | Target {r["Target"]}'
        )
    return "\n".join(lines)


# ------------------------------- UI
st.title("📈 Indian Market Breakout Pro")
st.caption("NSE F&O stocks · Early setups · Confirmed breakouts · Intraday + swing · 100-point setup score")

with st.sidebar:
    st.header("Universe & scan")
    st.write("Universe: **All NSE F&O stock underlyings**")
    refresh_seconds = st.selectbox("Auto-refresh", ["Manual", "60 seconds", "120 seconds", "300 seconds"])
    include_intraday = st.checkbox("Scan intraday (5m + 15m)", True)
    include_swing = st.checkbox("Scan swing (daily)", True)
    st.divider()
    st.subheader("Signal parameters")
    swing_lookback = st.selectbox("Swing resistance lookback (sessions)", [20, 40, 55, 100], index=2)
    intra_lookback = st.selectbox("Intraday resistance lookback (bars)", [12, 20, 30, 40], index=1)
    early_swing_pct = st.number_input("Early swing: % below resistance", 0.5, 8.0, 3.0, 0.5)
    early_intra_pct = st.number_input("Early intraday: % below resistance", 0.2, 4.0, 1.0, 0.1)
    early_above_pct = st.number_input("Early setup: max % above resistance", 0.0, 2.0, 0.5, 0.1)
    early_vol = st.number_input("Early setup minimum volume x average", 0.5, 3.0, 1.0, 0.1)
    swing_breakout_vol = st.number_input("Swing confirmation volume x average", 1.0, 5.0, 1.5, 0.1)
    intra_breakout_vol = st.number_input("Intraday confirmation volume x average", 1.0, 5.0, 1.5, 0.1)
    max_extension = st.number_input("Maximum extension above resistance (ATR)", 0.5, 4.0, 1.5, 0.1)
    max_base_atr = st.number_input("Maximum base width (ATR)", 2.0, 20.0, 8.0, 0.5)
    min_turnover = st.number_input("Minimum 20D turnover (₹ crore)", 1.0, 1000.0, 10.0, 1.0)
    st.divider()
    st.subheader("Risk framework (illustrative)")
    stop_atr = st.number_input("Swing stop (ATR)", 0.5, 4.0, 2.0, 0.25)
    intra_stop_atr = st.number_input("Intraday stop (ATR)", 0.5, 4.0, 1.5, 0.25)
    target_r = st.number_input("Target (R multiple)", 1.0, 5.0, 2.0, 0.25)
    st.divider()
    st.subheader("Telegram alerts")
    telegram_token = st.text_input("Bot token", type="password", help="Create a Telegram bot with BotFather. Keep this private.")
    telegram_chat = st.text_input("Chat ID", help="Your Telegram chat ID or channel ID.")
    alert_score = st.slider("Alert minimum score", 40, 95, 70, 5)
    auto_send = st.checkbox("Send Telegram alerts for new qualifying signals", False)
    st.caption("Credentials are used for this session only; do not commit them to source control.")

cfg = {
    "swing_lookback": int(swing_lookback), "intra_lookback": int(intra_lookback),
    "early_swing_pct": float(early_swing_pct), "early_intra_pct": float(early_intra_pct),
    "early_above_pct": float(early_above_pct), "early_vol": float(early_vol),
    "swing_breakout_vol": float(swing_breakout_vol), "intra_breakout_vol": float(intra_breakout_vol),
    "max_extension": float(max_extension), "max_base_atr": float(max_base_atr),
    "min_turnover": float(min_turnover), "stop_atr": float(stop_atr),
    "intra_stop_atr": float(intra_stop_atr), "target_r": float(target_r),
}

auto_seconds = {"Manual": None, "60 seconds": 60, "120 seconds": 120, "300 seconds": 300}[refresh_seconds]
auto_count = 0
if auto_seconds and st_autorefresh is not None:
    auto_count = st_autorefresh(interval=auto_seconds * 1000, key="breakout_auto_refresh")

col_a, col_b, col_c = st.columns([1, 1, 2])
run_button = col_a.button("🔎 Run full scan", type="primary", use_container_width=True)
refresh_button = col_b.button("↻ Refresh data", use_container_width=True)
if refresh_button:
    st.cache_data.clear()
    run_button = True
# Auto-refresh performs a fresh scan on each timer tick, not merely a UI rerender.
if auto_seconds and auto_count > 0:
    run_button = True

if run_button:
    symbols, universe_source = fetch_fno_universe()
    st.session_state["fno_symbols"] = symbols
    st.session_state["universe_source"] = universe_source
    daily_raw = pd.DataFrame()
    intra_raw = pd.DataFrame()
    daily_bench = pd.Series(dtype=float)
    intra_bench = pd.Series(dtype=float)
    all_rows = []
    with st.spinner(f"Scanning {len(symbols)} NSE F&O underlyings. This may take a few minutes..."):
        if include_swing:
            daily_raw = download_daily(tuple(symbols))
            daily_bench = index_close(download_index_daily())
        if include_intraday:
            intra_raw = download_intraday(tuple(symbols))
            intra_bench = index_close(download_index_intraday())

        progress = st.progress(0.0, text="Building signals...")
        for i, sym in enumerate(symbols):
            if include_swing:
                frame = get_symbol_frame(daily_raw, sym)
                if not frame.empty:
                    item = prepare_daily(frame, daily_bench, cfg, sym)
                    if item:
                        all_rows.append(item)
            if include_intraday:
                frame = get_symbol_frame(intra_raw, sym)
                if not frame.empty:
                    for tf in ["5m", "15m"]:
                        item = prepare_intraday(frame, intra_bench, cfg, sym, tf)
                        if item:
                            all_rows.append(item)
            progress.progress((i+1)/len(symbols), text=f"Processed {sym} ({i+1}/{len(symbols)})")
        progress.empty()

    result = pd.DataFrame(all_rows)
    if not result.empty:
        status_order = {"CONFIRMED BREAKOUT": 0, "BREAKOUT — WAIT FOR CONFIRMATION": 1,
                        "EARLY BREAKOUT": 2, "WATCHLIST": 3}
        result["_ord"] = result.Status.map(status_order).fillna(9)
        result = result.sort_values(["_ord", "Match score"], ascending=[True, False]).drop(columns="_ord")
    st.session_state["breakout_results"] = result
    st.session_state["last_scan_time"] = datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST")
    st.session_state["last_scan_universe"] = len(symbols)
    st.session_state["universe_source"] = universe_source

if "breakout_results" in st.session_state:
    result = st.session_state["breakout_results"].copy()
    st.caption(
        f'Last scan: {st.session_state.get("last_scan_time", "—")} · '
        f'{st.session_state.get("last_scan_universe", 0)} symbols · '
        f'Universe source: {st.session_state.get("universe_source", "—")}'
    )
    if result.empty:
        st.warning("No usable candles/signals returned. The public data source may be rate-limited or unavailable.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Early setups", int((result.Status == "EARLY BREAKOUT").sum()))
        c2.metric("Breakout attempts", int((result.Status == "BREAKOUT — WAIT FOR CONFIRMATION").sum()))
        c3.metric("Confirmed", int((result.Status == "CONFIRMED BREAKOUT").sum()))
        c4.metric("Highest score", f'{result["Match score"].max():.1f}/100')

        tab1, tab2, tab3 = st.tabs(["All signals", "Early breakouts", "Confirmed breakouts"])
        display_cols = ["Symbol", "Timeframe", "Status", "Match score", "Last price",
                        "Resistance", "Distance %", "Volume x avg", "RSI",
                        "RS vs NIFTY %", "Stop (ATR)", "Target"]
        with tab1:
            min_score_view = st.slider("Minimum score to display", 0, 100, 50, 5)
            show = result[result["Match score"] >= min_score_view]
            st.dataframe(show[display_cols], use_container_width=True, hide_index=True,
                         column_config={"Match score": st.column_config.ProgressColumn(
                             "Match score", min_value=0, max_value=100, format="%.1f")})
            st.download_button("Download all scan results CSV", show.to_csv(index=False).encode("utf-8"),
                               "nse_breakout_all_signals.csv", "text/csv")
        with tab2:
            early = result[result.Status == "EARLY BREAKOUT"]
            st.dataframe(early[display_cols], use_container_width=True, hide_index=True)
        with tab3:
            confirmed = result[result.Status == "CONFIRMED BREAKOUT"]
            st.dataframe(confirmed[display_cols], use_container_width=True, hide_index=True)

        st.subheader("100-point matching score")
        with st.expander("Score breakdown and interpretation", expanded=False):
            st.markdown("""
            | Component | Weight |
            |---|---:|
            | Resistance proximity / breakout quality | 20 |
            | Volume expansion | 15 |
            | Trend strength | 15 |
            | Base tightness | 15 |
            | Relative strength vs NIFTY | 10 |
            | Momentum (RSI) | 5 |
            | Risk / reward quality | 10 |
            | Liquidity | 10 |
            | **Total** | **100** |

            **80–100:** strong technical alignment; **70–79:** good candidate;
            **55–69:** developing setup; **below 55:** lower-priority watchlist.
            These bands are sorting conventions, not win probabilities.
            """)

        st.subheader("Alerts")
        eligible = result[(result.Status != "WATCHLIST") & (result["Match score"] >= alert_score)]
        st.write(f"{len(eligible)} signals currently meet your alert threshold.")
        if st.button("Send current qualifying signals to Telegram"):
            ok, message = send_telegram(telegram_token, telegram_chat,
                                        format_alerts(result, alert_score))
            (st.success if ok else st.error)(message)

        # Auto alerts only once per symbol/timeframe/status/date key per running session.
        if auto_send and not eligible.empty:
            if "sent_alert_keys" not in st.session_state:
                st.session_state["sent_alert_keys"] = set()
            date_key = datetime.now(IST).strftime("%Y-%m-%d")
            new_rows = []
            for _, row in eligible.iterrows():
                key = f'{date_key}|{row.Symbol}|{row.Timeframe}|{row.Status}'
                if key not in st.session_state["sent_alert_keys"]:
                    new_rows.append(row)
            if new_rows:
                message = format_alerts(pd.DataFrame(new_rows), alert_score)
                ok, msg = send_telegram(telegram_token, telegram_chat, message)
                if ok:
                    for row in new_rows:
                        st.session_state["sent_alert_keys"].add(
                            f'{date_key}|{row.Symbol}|{row.Timeframe}|{row.Status}')
                    st.success(f"Sent {len(new_rows)} new signal(s) to Telegram.")
                else:
                    st.warning(f"Telegram alert not sent: {msg}")

st.divider()
st.markdown("### Data and execution limitations")
st.warning(
    "This build uses Yahoo Finance through yfinance for both daily and 5-minute candles. "
    "It is suitable for prototyping and research, but it is not a guaranteed real-time NSE feed. "
    "Auto-refresh re-queries the public source; it does not turn delayed data into live data. "
    "For dependable live intraday alerts, connect a licensed broker feed (for example DhanHQ or Kite Connect)."
)
st.caption(
    "The universe endpoint may be blocked; if so, the app uses a fallback symbol list which may not exactly match "
    "the current F&O list. Confirm the exchange's current F&O eligible list. No orders are placed. "
    "Stop and target are illustrative ATR levels, not trade instructions. Educational research only."
)
