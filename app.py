import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title="Sam's Market Analysis", page_icon="📈", layout="wide")

# Private-use access control: configure SMA_ACCESS_PASSWORD in Streamlit Secrets.
_sma_password = st.secrets.get("SMA_ACCESS_PASSWORD", "")
if not _sma_password:
    st.error("Private access is not configured yet. Add SMA_ACCESS_PASSWORD in Streamlit App Settings → Secrets before using SMA.")
    st.stop()
if not st.session_state.get("sma_authenticated", False):
    st.title("🔒 Private SMA access")
    _entered = st.text_input("Enter your private dashboard password", type="password")
    if st.button("Unlock SMA", type="primary"):
        if _entered == _sma_password:
            st.session_state["sma_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

UPSTOX_ACCESS_TOKEN = st.secrets.get("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_INDEX_KEYS = {
    "NIFTY 50": "NSE_INDEX|Nifty 50",
    "NIFTY BANK": "NSE_INDEX|Nifty Bank",
}

@st.cache_data(ttl=5, show_spinner=False)
def upstox_ltp_snapshot(instrument_keys, token):
    """Fetch a private Upstox V3 LTP snapshot for instrument keys."""
    import requests
    response = requests.get(
        "https://api.upstox.com/v3/market-quote/ltp",
        params={"instrument_key": ",".join(instrument_keys)},
        headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
        timeout=15,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Upstox API returned HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError("Upstox did not return a successful market-data response.")
    return payload.get("data", {})

st.markdown("""
<style>
.main {background-color:#f7fafc}
.block-container {padding-top:1.2rem;padding-bottom:2rem}
.hero {background:linear-gradient(120deg,#10233b,#174b57);padding:1.2rem 1.5rem;border-radius:16px;color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0}
.hero p {color:#d4e7ef;margin:.35rem 0 0}
div[data-testid="stMetric"] {background:white;border:1px solid #e2e8f0;padding:12px;border-radius:12px}
</style>
<div class="hero">
<h1>📈 Sam's Market Analysis</h1>
<p>Market intelligence • Technical analysis • Intraday research • Paper-trading workspace</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "DATA NOTICE: Upstox quotes are available only when a valid private-use token is configured. "
    "Yahoo Finance remains the historical/chart fallback and may be delayed or incomplete. "
    "Technical labels are research indicators, not guaranteed forecasts or trading advice."
)

MARKETS = {
    "NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK",
    "DOW JONES": "^DJI", "S&P 500": "^GSPC", "NASDAQ": "^IXIC",
    "NIKKEI 225": "^N225", "HANG SENG": "^HSI",
    "USD/INR": "INR=X", "BRENT CRUDE": "BZ=F", "GOLD": "GC=F"
}

@st.cache_data(ttl=90, show_spinner=False)
def fetch_history(symbol, period="1mo", interval="1d"):
    """Return (dataframe, error message); cache successful and empty responses briefly."""
    try:
        df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
        if df is None or df.empty:
            return pd.DataFrame(), "Provider returned no rows. Symbol, interval, market hours or rate limit may be the cause."
        if "Close" not in df.columns:
            return pd.DataFrame(), "Provider response did not contain a Close price."
        df = df.dropna(subset=["Close"]).copy()
        if "Volume" not in df.columns:
            df["Volume"] = 0
        return df, ""
    except Exception as exc:
        return pd.DataFrame(), f"{type(exc).__name__}: {str(exc)[:240]}"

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
    out["VWAP"] = ((out["High"] + out["Low"] + close) / 3 * out["Volume"]).cumsum() / out["Volume"].replace(0, np.nan).cumsum()
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    return out

def get_history_with_fallback(symbol, period="5d", interval="15m"):
    df, err = fetch_history(symbol, period, interval)
    used = f"{period} / {interval}"
    if df.empty and interval != "1d":
        df, err = fetch_history(symbol, "3mo", "1d")
        used = "3mo / 1d (fallback)"
    return add_indicators(df), err, used

def direction_label(df):
    if df.empty or len(df) < 3:
        return "NO DATA", "Not enough price observations"
    last = df.iloc[-1]
    checks = []
    if pd.notna(last.get("EMA20")) and pd.notna(last.get("EMA50")):
        checks.append(bool(last["EMA20"] > last["EMA50"]))
    if pd.notna(last.get("RSI14")):
        checks.append(bool(last["RSI14"] >= 50))
    if pd.notna(last.get("MACD")) and pd.notna(last.get("MACD_Signal")):
        checks.append(bool(last["MACD"] > last["MACD_Signal"]))
    if not checks:
        return "WAIT", "Indicators are not ready"
    score = sum(checks) / len(checks)
    if score >= 2/3:
        return "BULLISH BIAS", f"{sum(checks)}/{len(checks)} checks positive"
    if score <= 1/3:
        return "BEARISH BIAS", f"{len(checks)-sum(checks)}/{len(checks)} checks negative"
    return "NEUTRAL / WAIT", "Signals are mixed"

def market_snapshot(name, symbol):
    df, err, used = get_history_with_fallback(symbol)
    if df.empty:
        return {"Market": name, "Status": "NO DATA", "Details": err}
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    price = float(last["Close"])
    change = price - float(prev["Close"])
    pct = change / float(prev["Close"]) * 100 if float(prev["Close"]) else np.nan
    bias, reason = direction_label(df)
    return {
        "Market": name, "Last price": round(price, 2),
        "Change": round(change, 2), "Change %": round(pct, 2),
        "Direction": bias, "Last bar": str(df.index[-1]),
        "Interval used": used, "Status": "Yahoo public data (not exchange-verified)"
    }

with st.sidebar:
    st.header("Workspace")
    page = st.radio("Choose module", ["Market Overview", "Upstox Live Data", "Chart & Indicators", "TradingView NIFTY Chart", "Intraday Watchlist", "Project Roadmap"])
    st.divider()
    st.caption("Version 1.2 • Private Upstox integration")
    st.caption("Sources: Upstox private API + Yahoo Finance fallback")
    if st.button("Lock private dashboard", use_container_width=True):
        st.session_state["sma_authenticated"] = False
        st.rerun()
    if st.button("🔄 Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.caption(f"Dashboard time: {datetime.now(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M:%S IST')}")

if page == "Market Overview":
    st.subheader("Indian market dashboard")
    cols = st.columns(2)
    for col, (name, symbol) in zip(cols, [("NIFTY 50", "^NSEI"), ("NIFTY BANK", "^NSEBANK")]):
        with col:
            with st.spinner(f"Loading {name}..."):
                df, err, used = get_history_with_fallback(symbol)
            st.markdown(f"**{name}**")
            if df.empty:
                st.error(f"{name} data unavailable: {err}")
            else:
                last, prev = df.iloc[-1], df.iloc[-2]
                price = float(last["Close"])
                pct = (price / float(prev["Close"]) - 1) * 100 if float(prev["Close"]) else 0
                bias, reason = direction_label(df)
                st.metric("Last available price", f"{price:,.2f}", f"{pct:+.2f}%")
                st.markdown(f"**Direction:** {bias}  \n{reason}")
                st.caption(f"Last bar: {df.index[-1]} • Data interval: {used}")
                st.line_chart(df[["Close", "EMA20", "EMA50"]].dropna(), use_container_width=True)
    st.divider()
    st.subheader("Global market snapshot")
    with st.spinner("Loading global markets..."):
        rows = [market_snapshot(n, s) for n, s in MARKETS.items() if n not in ("NIFTY 50", "NIFTY BANK")]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info("Direction is a simple rule-based technical bias, not an AI prediction or guaranteed forecast. Public-feed timestamps are shown so you can judge data freshness.")

elif page == "Upstox Live Data":
    st.subheader("Upstox live market data")
    st.caption("Private-use Upstox V3 LTP snapshots. These are live quote snapshots when the exchange is trading; this page does not yet stream continuous WebSocket ticks or build candles from the feed.")
    if not UPSTOX_ACCESS_TOKEN:
        st.warning("Upstox token is not configured. Add UPSTOX_ACCESS_TOKEN to Streamlit Secrets. Never paste it into chat or commit it to GitHub.")
    else:
        keys = list(UPSTOX_INDEX_KEYS.values())
        try:
            data = upstox_ltp_snapshot(keys, UPSTOX_ACCESS_TOKEN)
            rows = []
            for label, key in UPSTOX_INDEX_KEYS.items():
                quote = data.get(key) or data.get(key.replace("|", ":"))
                if quote:
                    ltp = float(quote.get("last_price", 0) or 0)
                    prev = float(quote.get("cp", 0) or 0)
                    change = ltp - prev if prev else 0
                    pct = (change / prev * 100) if prev else 0
                    rows.append({"Index": label, "Live LTP": ltp, "Previous close": prev, "Change": change, "Change %": pct, "Volume": quote.get("volume"), "Last trade qty": quote.get("ltq")})
                else:
                    rows.append({"Index": label, "Status": "No quote returned; verify instrument key / market status"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(f"Snapshot fetched at {datetime.now(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M:%S IST')}")
        except Exception as exc:
            st.error(f"Upstox data request failed: {type(exc).__name__}: {str(exc)[:300]}")
            st.info("Check that the Analytics Token is valid and the Upstox instrument keys are current.")
    st.divider()
    st.markdown("**Fetch a quote for another instrument**")
    custom_key = st.text_input("Upstox instrument key", value="NSE_EQ|INE002A01018", help="Use the exact instrument_key from Upstox instrument master.")
    if st.button("Get Upstox quote", disabled=not bool(UPSTOX_ACCESS_TOKEN)):
        try:
            result = upstox_ltp_snapshot([custom_key.strip()], UPSTOX_ACCESS_TOKEN)
            st.json(result)
        except Exception as exc:
            st.error(f"Quote request failed: {type(exc).__name__}: {str(exc)[:300]}")
    st.info("Upstox API data is restricted to your own private analysis. Do not share this dashboard or its market data with other users.")

elif page == "Chart & Indicators":
    st.subheader("Price chart and technical indicators")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        symbol = st.text_input("Yahoo Finance symbol", value="^NSEI", help="Examples: ^NSEI, ^NSEBANK, RELIANCE.NS, TCS.NS")
    with c2:
        period = st.selectbox("History", ["5d", "1mo", "3mo", "6mo", "1y"], index=2)
    with c3:
        interval = st.selectbox("Interval", ["5m", "15m", "30m", "1h", "1d"], index=1)
    if st.button("Load chart", type="primary"):
        st.session_state["chart_request"] = (symbol.strip(), period, interval)
    request = st.session_state.get("chart_request", ("^NSEI", "3mo", "1d"))
    symbol, period, interval = request
    requested_period = period
    # Yahoo Finance limits intraday history; keep intraday requests within a safe window.
    if interval != "1d" and period in ("3mo", "6mo", "1y"):
        period = "1mo"
        st.info(f"Yahoo Finance intraday limit: changed history from {requested_period} to 1mo for the {interval} chart.")

    with st.spinner(f"Loading {symbol}..."):
        df, err = fetch_history(symbol, period, interval)
        used_interval = interval
        used_period = period
        # If intraday data is unavailable, try daily candles so the chart can still load.
        if df.empty and interval != "1d":
            df, daily_err = fetch_history(symbol, "3mo", "1d")
            if not df.empty:
                used_interval = "1d (daily fallback)"
                used_period = "3mo"
            else:
                err = f"Intraday request: {err} Daily fallback: {daily_err}"
        df = add_indicators(df)
    if df.empty:
        st.error(f"No chart data for {symbol}. {err}")
    else:
        if used_interval != interval:
            st.warning("Intraday data was unavailable, so the chart is showing daily candles instead.")
        bias, reason = direction_label(df)
        last = df.iloc[-1]
        a, b, c = st.columns(3)
        a.metric("Last close", f"{float(last['Close']):,.2f}")
        b.metric("RSI (14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "N/A")
        c.metric("Technical direction", bias)
        st.caption(f"{reason} • Last data bar: {df.index[-1]} • Data: {used_period} / {used_interval}")
        st.subheader("Price, EMA 20 and EMA 50")
        st.line_chart(df[["Close", "EMA20", "EMA50"]].dropna(), use_container_width=True)
        st.subheader("RSI (14)")
        st.line_chart(df[["RSI14"]].dropna(), use_container_width=True)
        st.subheader("MACD")
        st.line_chart(df[["MACD", "MACD_Signal"]].dropna(), use_container_width=True)
        st.subheader("Volume")
        st.bar_chart(df[["Volume"]].tail(100), use_container_width=True)
        st.dataframe(df.tail(10), use_container_width=True)

elif page == "TradingView NIFTY Chart":
    st.subheader("TradingView NIFTY 50 chart")
    st.caption("Use the expand control on the chart to enter full-screen mode. Press Esc or use your browser's back control to exit.")
    components.html(
        """
        <style>
          html, body { margin:0; padding:0; background:#131722; }
          #tv-shell { position:relative; width:100%; height:680px; background:#131722; }
          #tv-shell:fullscreen { width:100vw; height:100vh; }
          #tv-shell:-webkit-full-screen { width:100vw; height:100vh; }
          #tv-chart { width:100%; height:100%; }
          #tv-expand {
            position:absolute; z-index:10; top:10px; right:12px;
            padding:8px 12px; border:1px solid #64748b; border-radius:6px;
            background:#1e293b; color:#fff; font:14px Arial,sans-serif;
            cursor:pointer;
          }
          #tv-expand:hover { background:#334155; }
          #tv-shell:fullscreen #tv-expand,
          #tv-shell:-webkit-full-screen #tv-expand { top:14px; right:18px; }
        </style>
        <div id="tv-shell">
          <button id="tv-expand" type="button" aria-label="Expand chart to full screen">⛶ Full screen</button>
          <div id="tv-chart" class="tradingview-widget-container">
            <div class="tradingview-widget-container__widget" style="height:100%;width:100%"></div>
            <div class="tradingview-widget-copyright">
              <a href="https://www.tradingview.com/symbols/NSE-NIFTY/" rel="noopener nofollow" target="_blank">NIFTY chart</a>
              <span> by TradingView</span>
            </div>
            <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
            {
              "allow_symbol_change": true,
              "calendar": false,
              "details": true,
              "hide_side_toolbar": false,
              "hide_top_toolbar": false,
              "interval": "5",
              "locale": "en",
              "save_image": false,
              "style": "1",
              "symbol": "NSE:NIFTY",
              "theme": "dark",
              "timezone": "Asia/Kolkata",
              "withdateranges": true,
              "autosize": true
            }
            </script>
          </div>
        </div>
        <script>
          const shell = document.getElementById('tv-shell');
          const expand = document.getElementById('tv-expand');
          expand.addEventListener('click', async () => {
            try {
              if (!document.fullscreenElement) {
                if (shell.requestFullscreen) await shell.requestFullscreen();
                else if (shell.webkitRequestFullscreen) shell.webkitRequestFullscreen();
              } else if (document.exitFullscreen) {
                await document.exitFullscreen();
              }
            } catch (error) {
              expand.textContent = 'Full screen unavailable';
            }
          });
          const updateLabel = () => {
            expand.textContent = document.fullscreenElement ? '⤢ Exit full screen' : '⛶ Full screen';
          };
          document.addEventListener('fullscreenchange', updateLabel);
          document.addEventListener('webkitfullscreenchange', updateLabel);
        </script>
        """,
        height=700,
        scrolling=False
    )
    st.info("TradingView's free embedded widgets can show delayed exchange data. A TradingView paid plan or personal real-time data add-on does not make the embedded widget real-time. Use the chart for visual reference, not as an automated signal/data feed.")

elif page == "Intraday Watchlist":
    st.subheader("Intraday stock research scanner")
    st.info("Enter Yahoo Finance symbols. This is a watchlist scanner, not a complete NSE market scan.")
    raw = st.text_area("Symbols, one per line", value="RELIANCE.NS\nTCS.NS\nINFY.NS\nHDFCBANK.NS\nICICIBANK.NS\nSBIN.NS\nLT.NS\nITC.NS")
    interval = st.selectbox("Scanner interval", ["5m", "15m", "30m", "1h"], index=1)
    if st.button("Scan watchlist", type="primary"):
        symbols = list(dict.fromkeys(x.strip() for x in raw.splitlines() if x.strip()))[:30]
        results = []
        progress = st.progress(0)
        for i, symbol in enumerate(symbols):
            df, err = fetch_history(symbol, "5d", interval)
            df = add_indicators(df)
            if df.empty:
                results.append({"Symbol": symbol, "Direction": "NO DATA", "Details": err})
            else:
                bias, reason = direction_label(df)
                last = df.iloc[-1]
                results.append({
                    "Symbol": symbol, "Last price": round(float(last["Close"]), 2),
                    "RSI(14)": round(float(last["RSI14"]), 1) if pd.notna(last["RSI14"]) else None,
                    "Direction": bias, "Signal notes": reason, "Last bar": str(df.index[-1])
                })
            progress.progress((i + 1) / max(len(symbols), 1))
        progress.empty()
        result_df = pd.DataFrame(results)
        st.dataframe(result_df, use_container_width=True, hide_index=True)
        st.download_button("Download scan CSV", result_df.to_csv(index=False).encode("utf-8"),
                           file_name="sma_watchlist.csv", mime="text/csv")

elif page == "Project Roadmap":
    st.subheader("Upgradeable project roadmap")
    roadmap = [
        ("Foundation", "Dashboard, provider interface and data-status labels", "Prototype"),
        ("Market data", "Authorised NSE feed, GIFT Nifty and historical store", "Needs provider"),
        ("Technical analysis", "Candles, RSI, MACD, VWAP and volume", "Starter indicators included"),
        ("Institutional intelligence", "Published FII/DII, bulk/block deals and disclosures", "Planned"),
        ("Derivatives", "Futures OI, options chain, PCR, IV and Greeks", "Needs suitable data"),
        ("News intelligence", "Global news, macro events and geopolitical classification", "Planned"),
        ("AI validation", "Backtesting, walk-forward testing and paper journal", "Planned"),
    ]
    st.table(pd.DataFrame(roadmap, columns=["Module", "Scope", "Status"]))
    st.warning("Research prototype only. It does not place orders or guarantee prediction accuracy.")

st.divider()
st.caption("Sam's Market Analysis • Educational research prototype • Public market data may be delayed or unavailable.")
