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


@st.cache_data(ttl=20, show_spinner=False)
def upstox_option_chain(token, expiry_keyword="current_week"):
    """Fetch NIFTY option-chain OI and previous-OI data from Upstox."""
    import requests
    response = requests.get(
        "https://api.upstox.com/v2/option/chain",
        params={"instrument_key": "NSE_INDEX|Nifty 50", "expiry_date": expiry_keyword},
        headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
        timeout=20,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Upstox option-chain API HTTP {response.status_code}: {response.text[:250]}")
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError("Upstox option-chain request did not return success.")
    rows = payload.get("data") or []
    if not rows:
        raise RuntimeError("Upstox returned an empty NIFTY option chain for this expiry.")
    return rows


def analyse_option_oi(chain, spot):
    """Summarise near-ATM OI buildup/unwinding; direction is a weighted market bias."""
    df = pd.DataFrame(chain)
    if df.empty:
        raise ValueError("Option chain is empty.")
    df["distance"] = (pd.to_numeric(df["strike_price"], errors="coerce") - float(spot)).abs()
    near = df.nsmallest(11, "distance").copy()
    records = []
    call_change_total = put_change_total = 0.0
    call_oi_total = put_oi_total = 0.0
    bullish_points = bearish_points = 0.0
    for _, row in near.iterrows():
        strike = float(row["strike_price"])
        entry = {"Strike": int(strike)}
        for side, label in (("call_options", "CE"), ("put_options", "PE")):
            option = row.get(side) or {}
            md = option.get("market_data") or {}
            ltp = float(md.get("ltp") or 0)
            close = float(md.get("close_price") or 0)
            oi = float(md.get("oi") or 0)
            prev_oi = float(md.get("prev_oi") or 0)
            change = oi - prev_oi
            pct = (change / prev_oi * 100) if prev_oi else 0.0
            entry[f"{label} OI"] = int(oi)
            entry[f"{label} OI change"] = int(change)
            entry[f"{label} change %"] = round(pct, 2)
            if label == "CE":
                call_change_total += change
                call_oi_total += oi
            else:
                put_change_total += change
                put_oi_total += oi
            if close > 0 and abs(change) > 0:
                premium_up = ltp >= close
                oi_up = change > 0
                if label == "CE":
                    # Calls: premium up + OI up is long buildup; premium down + OI up is short buildup.
                    bullish_points += 1 if (premium_up and oi_up) else 0
                    bearish_points += 1 if ((not premium_up) and oi_up) else 0
                    bullish_points += 0.5 if (premium_up and (not oi_up)) else 0
                    bearish_points += 0.5 if ((not premium_up) and (not oi_up)) else 0
                else:
                    # Puts: premium down + OI up is short buildup (bullish); premium up + OI up is long buildup.
                    bullish_points += 1 if ((not premium_up) and oi_up) else 0
                    bearish_points += 1 if (premium_up and oi_up) else 0
                    bullish_points += 0.5 if ((not premium_up) and (not oi_up)) else 0
                    bearish_points += 0.5 if (premium_up and (not oi_up)) else 0
        records.append(entry)
    net = put_change_total - call_change_total
    if bullish_points > bearish_points * 1.15:
        bias = "BULLISH"
        explanation = "Near-ATM put/call premium and OI combinations lean bullish."
    elif bearish_points > bullish_points * 1.15:
        bias = "BEARISH"
        explanation = "Near-ATM put/call premium and OI combinations lean bearish."
    else:
        bias = "NEUTRAL"
        explanation = "Near-ATM OI signals are mixed; no directional OI confirmation."
    pcr = (put_oi_total / call_oi_total) if call_oi_total else None
    call_oi_by_strike = near["call_options"].map(lambda x: float((x or {}).get("market_data", {}).get("oi") or 0))
    put_oi_by_strike = near["put_options"].map(lambda x: float((x or {}).get("market_data", {}).get("oi") or 0))
    call_wall = int(near.loc[call_oi_by_strike.idxmax(), "strike_price"])
    put_wall = int(near.loc[put_oi_by_strike.idxmax(), "strike_price"])
    return {
        "direction": bias, "explanation": explanation,
        "call_wall": call_wall, "put_wall": put_wall,
        "call_change": call_change_total, "put_change": put_change_total,
        "net_put_minus_call": net, "pcr": pcr,
        "table": pd.DataFrame(records),
        "expiry": str(chain[0].get("expiry", "current_week")),
        "spot": float(spot),
    }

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

def simulate_nifty_signal(df, strike_step=50, oi_summary=None):
    """Transparent rule-based intraday scenario score; not a trained AI model."""
    if df.empty or len(df) < 55:
        return None, "At least 55 intraday candles are needed for a stable indicator snapshot."
    d = add_indicators(df).dropna(subset=["EMA20", "EMA50", "RSI14", "MACD", "MACD_Signal"])
    if len(d) < 10:
        return None, "Indicators are not ready yet."
    last = d.iloc[-1]
    prev = d.iloc[-2]
    score = 0
    checks = []
    checks.append(("EMA trend", bool(last["EMA20"] > last["EMA50"]), 2))
    checks.append(("MACD momentum", bool(last["MACD"] > last["MACD_Signal"]), 1))
    checks.append(("RSI above 50", bool(last["RSI14"] > 50), 1))
    checks.append(("Price above VWAP", bool(pd.notna(last["VWAP"]) and last["Close"] > last["VWAP"]), 1))
    checks.append(("Latest candle rising", bool(last["Close"] > prev["Close"]), 1))
    if oi_summary and oi_summary.get("direction") in ("BULLISH", "BEARISH"):
        checks.append(("Options OI change", oi_summary["direction"] == "BULLISH", 2))
    for _, positive, weight in checks:
        score += weight if positive else -weight
    max_score = sum(weight for _, _, weight in checks)
    strength = round(abs(score) / max_score * 100)
    if score >= 3:
        direction, action = "BULLISH", "BUY CALL (CE)"
    elif score <= -3:
        direction, action = "BEARISH", "BUY PUT (PE)"
    else:
        direction, action = "SIDEWAYS / MIXED", "NO TRADE"
    spot = float(last["Close"])
    atm = int(round(spot / strike_step) * strike_step)
    if direction == "BULLISH":
        strikes = {"Preferred candidate": f"NIFTY {atm} CE (ATM)", "Alternative": f"NIFTY {atm - strike_step} CE (1-step ITM)"}
    elif direction == "BEARISH":
        strikes = {"Preferred candidate": f"NIFTY {atm} PE (ATM)", "Alternative": f"NIFTY {atm + strike_step} PE (1-step ITM)"}
    else:
        strikes = {"Preferred candidate": "No strike suggested", "Alternative": "Wait for a directional setup"}
    recent = d.tail(14)
    true_range = pd.concat([
        recent["High"] - recent["Low"],
        (recent["High"] - recent["Close"].shift()).abs(),
        (recent["Low"] - recent["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    atr = float(true_range.mean()) if not true_range.empty else 0.0
    return {
        "direction": direction, "action": action, "strength": strength,
        "spot": spot, "atm": atm, "strikes": strikes,
        "atr": atr, "checks": checks, "last_bar": str(d.index[-1]),
        "entry_low": spot - 0.15 * atr, "entry_high": spot + 0.15 * atr,
        "invalid_below": spot - atr, "invalid_above": spot + atr,
        "target_up": spot + 1.5 * atr, "target_down": spot - 1.5 * atr,
    }, ""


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
    page = st.radio("Choose module", ["Market Overview", "Upstox Live Data", "NIFTY Signal Lab", "Chart & Indicators", "TradingView NIFTY Chart", "Intraday Watchlist", "Project Roadmap"])
    st.divider()
    st.caption("Version 1.3 • Options OI confirmation")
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


elif page == "NIFTY Signal Lab":
    st.subheader("NIFTY simulated market direction")
    st.caption("Rule-based scenario engine using intraday candles and technical indicators. This is not a trained AI model or a guaranteed forecast.")
    c1, c2 = st.columns(2)
    with c1:
        signal_interval = st.selectbox("Signal timeframe", ["5m", "15m", "30m"], index=1)
    with c2:
        strike_step = st.selectbox("NIFTY strike interval", [50], index=0)
    if st.button("Run NIFTY simulation", type="primary"):
        st.session_state["run_nifty_simulation"] = True
    if st.session_state.get("run_nifty_simulation", False):
        with st.spinner("Loading NIFTY candles and calculating scenario..."):
            sim_df, sim_err = fetch_history("^NSEI", "5d", signal_interval)
            if sim_df.empty:
                sim_df, sim_err = fetch_history("^NSEI", "1mo", "15m")
                signal_interval_used = "15m fallback"
            else:
                signal_interval_used = signal_interval
            oi_summary = None
            oi_error = ""
            if UPSTOX_ACCESS_TOKEN:
                try:
                    raw_chain = upstox_option_chain(UPSTOX_ACCESS_TOKEN, "current_week")
                    oi_spot = float(raw_chain[0].get("underlying_spot_price") or sim_df["Close"].iloc[-1])
                    oi_summary = analyse_option_oi(raw_chain, oi_spot)
                except Exception as exc:
                    oi_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            result, analysis_error = simulate_nifty_signal(sim_df, strike_step, oi_summary)
        if result is None:
            st.error(analysis_error or sim_err)
        else:
            direction_color = "normal" if result["direction"] == "SIDEWAYS / MIXED" else ("off" if result["direction"] == "BEARISH" else "normal")
            st.metric("Simulated direction", result["direction"])
            st.metric("Signal strength (rule agreement)", f'{result["strength"]}%')
            if result["action"] == "BUY CALL (CE)":
                st.success("BUY CALL (CE) setup — confirmation required")
            elif result["action"] == "BUY PUT (PE)":
                st.error("BUY PUT (PE) setup — confirmation required")
            else:
                st.warning("NO TRADE — signals are mixed")
            a, b, c = st.columns(3)
            a.metric("NIFTY reference", f'{result["spot"]:,.2f}')
            b.metric("ATM strike estimate", f'{result["atm"]:,}')
            c.metric("Timeframe", signal_interval_used)
            st.markdown("**Provisional strike candidates**")
            st.write(result["strikes"]["Preferred candidate"])
            st.write(result["strikes"]["Alternative"])
            st.caption("Strike numbers are calculated from the underlying spot and 50-point strike spacing. They are not checked against the live option chain, expiry availability, premium, bid/ask spread, OI or liquidity.")
            st.markdown("**Underlying reference levels (not option premium levels)**")
            levels = pd.DataFrame([
                {"Level": "Reference zone", "NIFTY level": f'{result["entry_low"]:,.2f} – {result["entry_high"]:,.2f}'},
                {"Level": "Bullish scenario target", "NIFTY level": f'{result["target_up"]:,.2f}'},
                {"Level": "Bearish scenario target", "NIFTY level": f'{result["target_down"]:,.2f}'},
                {"Level": "Bullish invalidation", "NIFTY level": f'Below {result["invalid_below"]:,.2f}'},
                {"Level": "Bearish invalidation", "NIFTY level": f'Above {result["invalid_above"]:,.2f}'},
            ])
            st.dataframe(levels, use_container_width=True, hide_index=True)
            st.markdown("**Signal components**")
            component_rows = [{"Indicator": name, "Bullish check": "Yes" if positive else "No", "Weight": weight} for name, positive, weight in result["checks"]]
            st.dataframe(pd.DataFrame(component_rows), use_container_width=True, hide_index=True)
            st.caption(f'Last candle used: {result["last_bar"]}. Price candles: Yahoo Finance; may be delayed or incomplete.')
            st.markdown("### Options OI confirmation (Upstox)")
            if oi_summary:
                oi_a, oi_b, oi_c, oi_d = st.columns(4)
                oi_a.metric("OI bias", oi_summary["direction"])
                oi_b.metric("Call OI change", f'{oi_summary["call_change"]:+,.0f}')
                oi_c.metric("Put OI change", f'{oi_summary["put_change"]:+,.0f}')
                oi_d.metric("Near-ATM PCR", f'{oi_summary["pcr"]:.2f}' if oi_summary["pcr"] is not None else "N/A")
                oi_e, oi_f = st.columns(2)
                oi_e.metric("Highest CE OI strike", f'{oi_summary["call_wall"]:,}')
                oi_f.metric("Highest PE OI strike", f'{oi_summary["put_wall"]:,}')
                st.caption(f'Expiry: {oi_summary["expiry"]} • {oi_summary["explanation"]} • OI is current vs previous-session OI, not tick-by-tick intraday change.')
                st.dataframe(oi_summary["table"], use_container_width=True, hide_index=True)
            elif not UPSTOX_ACCESS_TOKEN:
                st.info("Configure UPSTOX_ACCESS_TOKEN in Streamlit Secrets to enable live option-chain OI confirmation. The direction score currently excludes OI.")
            else:
                st.warning(f"OI data unavailable; technical signal is shown without OI confirmation. {oi_error}")
    else:
        st.info("Tap Run NIFTY simulation to calculate the latest available scenario.")
    st.warning("Research / paper-trading only. This module does not verify option-chain conditions, calculate option premiums or place orders. Avoid acting on a signal without checking live prices, liquidity, expiry and risk. I'm not a financial advisor.")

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
    st.caption("Default symbol: NSE:NIFTY — NIFTY 50 Index. The chart opens on NIFTY 50; you can change symbols from TradingView controls if needed.")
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
