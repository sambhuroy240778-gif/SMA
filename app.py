import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="Sam's Market Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Sam's Market Analysis
# Educational market dashboard.
# Public Yahoo Finance data is not an exchange-authorised live feed.
# -----------------------------

st.markdown("""
<style>
    .main {background-color: #f7fafc;}
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    .hero {
        background: linear-gradient(120deg, #10233b, #174b57);
        padding: 1.25rem 1.5rem; border-radius: 18px; color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin: 0;}
    .hero p {color: #d4e7ef; margin: .35rem 0 0 0;}
    .small-note {color: #64748b; font-size: .85rem;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e2e8f0;
        padding: 12px; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>📈 Sam's Market Analysis</h1>
  <p>Market intelligence • Technical analysis • Intraday research • Paper-trading workspace</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "DATA NOTICE: This prototype uses Yahoo Finance public data where available. "
    "It is not a guaranteed live NSE feed; quotes may be delayed, incomplete or unavailable. "
    "Do not use this prototype to place real-money trades."
)

MARKETS = {
    "NIFTY 50": "^NSEI",
    "NIFTY BANK": "^NSEBANK",
    "DOW JONES": "^DJI",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "NIKKEI 225": "^N225",
    "HANG SENG": "^HSI",
    "USD/INR": "INR=X",
    "BRENT CRUDE": "BZ=F",
    "GOLD": "GC=F",
}

def fetch_history(symbol, period="1mo", interval="1d"):
    try:
        df = yf.Ticker(symbol).history(
            period=period, interval=interval, auto_adjust=False
        )
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.dropna(subset=["Close"])
        return df
    except Exception:
        return pd.DataFrame()

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def add_indicators(df):
    if df.empty:
        return df
    out = df.copy()
    close = out["Close"]
    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["RSI14"] = rsi(close)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["Volume_Avg20"] = out["Volume"].rolling(20).mean()
    return out

def direction_label(df):
    if len(df) < 3:
        return "INSUFFICIENT DATA", "Not enough observations"
    last = df.iloc[-1]
    prev = df.iloc[-2]
    checks = []
    if pd.notna(last.get("EMA20")) and pd.notna(last.get("EMA50")):
        checks.append(last["EMA20"] > last["EMA50"])
    if pd.notna(last.get("RSI14")):
        checks.append(last["RSI14"] >= 50)
    if pd.notna(last.get("MACD")) and pd.notna(last.get("MACD_Signal")):
        checks.append(last["MACD"] > last["MACD_Signal"])
    if not checks:
        return "INSUFFICIENT DATA", "Indicators not ready"
    score = sum(bool(x) for x in checks) / len(checks)
    if score >= 0.67:
        return "BULLISH BIAS", f"{sum(checks)}/{len(checks)} indicator checks positive"
    if score <= 0.33:
        return "BEARISH BIAS", f"{len(checks)-sum(checks)}/{len(checks)} indicator checks negative"
    return "MIXED / WAIT", "Signals are not aligned"

def market_snapshot(name, ticker):
    hist = fetch_history(ticker, period="5d", interval="15m")
    if hist.empty:
        hist = fetch_history(ticker, period="1mo", interval="1d")
    if hist.empty:
        return {"Market": name, "Status": "UNAVAILABLE"}
    latest = hist.iloc[-1]
    prior = hist.iloc[-2] if len(hist) > 1 else latest
    price = float(latest["Close"])
    change = price - float(prior["Close"])
    pct = (change / float(prior["Close"]) * 100) if float(prior["Close"]) else np.nan
    return {
        "Market": name,
        "Last available price": round(price, 2),
        "Change": round(change, 2),
        "Change %": round(pct, 2),
        "Volume": int(latest.get("Volume", 0) or 0),
        "Data bar timestamp": str(hist.index[-1]),
        "Status": "PUBLIC FEED — LIVE STATUS NOT VERIFIED"
    }

def safe_stock_history(ticker, period="1mo", interval="15m"):
    return add_indicators(fetch_history(ticker, period, interval))

with st.sidebar:
    st.header("Workspace")
    page = st.radio(
        "Choose module",
        ["Market Overview", "Chart & Indicators", "Intraday Watchlist", "Project Roadmap"]
    )
    st.divider()
    st.caption("Version 1.0 • Modular prototype")
    st.caption("Data source: Yahoo Finance public endpoints")

if page == "Market Overview":
    st.subheader("Global and Indian market overview")
    if st.button("Refresh public data", type="primary"):
        st.cache_data.clear()
    rows = []
    progress = st.progress(0)
    for i, (name, ticker) in enumerate(MARKETS.items()):
        rows.append(market_snapshot(name, ticker))
        progress.progress((i + 1) / len(MARKETS))
    progress.empty()
    table = pd.DataFrame(rows)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption(
        "GIFT Nifty, NSE live market depth, futures/options chain and exchange FII/DII "
        "feeds are not included in this public-data prototype."
    )
    st.subheader("What the dashboard currently supports")
    c1, c2, c3 = st.columns(3)
    c1.metric("Market symbols configured", len(MARKETS))
    c2.metric("Technical indicators", "EMA, RSI, MACD")
    c3.metric("Trading mode", "Research / paper only")

elif page == "Chart & Indicators":
    st.subheader("Price history and technical indicators")
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ticker = st.text_input("Yahoo Finance symbol", value="^NSEI",
                               help="Examples: ^NSEI, RELIANCE.NS, TCS.NS, INFY.NS")
    with col2:
        period = st.selectbox("History", ["5d", "1mo", "3mo", "6mo", "1y"], index=2)
    with col3:
        interval = st.selectbox("Interval", ["5m", "15m", "30m", "1h", "1d"], index=1)
    if st.button("Load chart", type="primary"):
        st.session_state["chart_request"] = (ticker.strip(), period, interval)
    request = st.session_state.get("chart_request")
    if request:
        ticker, period, interval = request
        df = safe_stock_history(ticker, period, interval)
        if df.empty:
            st.error("No data returned. Check the symbol, interval or data-provider availability.")
        else:
            st.line_chart(df[["Close", "EMA20", "EMA50"]].dropna(), use_container_width=True)
            st.line_chart(df[["RSI14"]].dropna(), use_container_width=True)
            st.line_chart(df[["MACD", "MACD_Signal"]].dropna(), use_container_width=True)
            st.bar_chart(df[["Volume"]].tail(100), use_container_width=True)
            bias, reason = direction_label(df)
            st.info(f"Rule-based educational signal: **{bias}** — {reason}")
            st.dataframe(df.tail(10), use_container_width=True)
            st.caption("Indicators are descriptive calculations, not reliable standalone forecasts.")

elif page == "Intraday Watchlist":
    st.subheader("Intraday stock research scanner")
    st.info(
        "The initial version accepts a user-defined watchlist. A full-market NSE scan "
        "requires an authorised, sufficiently broad market-data source and exchange-compliant use."
    )
    raw = st.text_area(
        "Enter Yahoo Finance symbols, one per line",
        value="RELIANCE.NS\nTCS.NS\nINFY.NS\nHDFCBANK.NS\nICICIBANK.NS\nSBIN.NS\nLT.NS\nITC.NS"
    )
    interval = st.selectbox("Scanner interval", ["5m", "15m", "30m", "1h"], index=1)
    if st.button("Scan watchlist", type="primary"):
        symbols = list(dict.fromkeys(
            x.strip() for x in raw.splitlines() if x.strip()
        ))[:30]
        results = []
        bar = st.progress(0)
        for i, symbol in enumerate(symbols):
            df = safe_stock_history(symbol, "5d", interval)
            if df.empty:
                results.append({"Symbol": symbol, "Direction": "NO DATA"})
            else:
                bias, reason = direction_label(df)
                last = df.iloc[-1]
                results.append({
                    "Symbol": symbol,
                    "Last price": round(float(last["Close"]), 2),
                    "RSI(14)": round(float(last["RSI14"]), 1) if pd.notna(last["RSI14"]) else None,
                    "Volume": int(last["Volume"]),
                    "Direction": bias,
                    "Signal notes": reason,
                    "Data bar timestamp": str(df.index[-1])
                })
            bar.progress((i + 1) / max(len(symbols), 1))
        bar.empty()
        result_df = pd.DataFrame(results)
        if "Direction" in result_df:
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download scan results CSV",
                result_df.to_csv(index=False).encode("utf-8"),
                file_name="sams_market_analysis_scan.csv",
                mime="text/csv"
            )

elif page == "Project Roadmap":
    st.subheader("Upgradeable project roadmap")
    roadmap = [
        ("Foundation", "Dashboard, modular provider interface and data-status labels", "Prototype"),
        ("Market data", "Authorised live NSE feed, GIFT Nifty, global indices and historical store", "Needs provider"),
        ("Technical analysis", "Candles, RSI, MACD, VWAP, volume and chart patterns", "Starter indicators included"),
        ("Institutional intelligence", "Published FII/DII, bulk/block deals and disclosures", "Planned"),
        ("Derivatives", "Futures OI, options chain, PCR, IV and Greeks", "Needs suitable data"),
        ("News intelligence", "Global news, macro events and geopolitical classification", "Planned"),
        ("AI validation", "Backtesting, walk-forward testing, calibration and paper journal", "Planned"),
        ("In-app upgrades", "Provider settings, model versions and configurable modules", "Architecture planned"),
    ]
    st.table(pd.DataFrame(roadmap, columns=["Module", "Scope", "Status"]))
    st.warning(
        "The current build is a research prototype. It does not place orders, "
        "recommend real-money trades or guarantee prediction accuracy."
    )

st.divider()
st.caption(
    "Sam's Market Analysis • Educational research prototype • "
    f"Page generated {datetime.now(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M:%S IST')}"
)