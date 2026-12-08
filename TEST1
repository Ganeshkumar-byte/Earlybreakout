    target_r = st.number_input("Illustrative target (R)", 1.0, 5.0, 2.0, 0.25)
    show_watchlist = st.checkbox("Include lower-scoring watchlist stocks", True)

scan_clicked = st.button("🔎 Run NSE breakout scan", type="primary", use_container_width=True)

if scan_clicked:
    if universe_name == "Custom":
        symbols = sorted({s.strip().upper().replace(".NS", "")
                          for s in custom_text.split(",") if s.strip()})
    else:
        symbols = get_universe(universe_name)
    p = {
        "period": "5y" if period_label == "5 years" else "2y",
        "lookback": int(lookback), "min_turnover": float(min_turnover),
        "early_volume": float(min_volume), "breakout_volume": float(breakout_volume),
        "early_distance": float(early_distance), "early_overshoot": float(early_overshoot),
        "max_extension": float(max_extension), "base_atr": float(base_atr),
        "stop_atr": float(stop_atr), "target_r": float(target_r),
    }
    with st.spinner(f"Downloading daily prices and scanning {len(symbols)} stocks..."):
        result = run_scan(symbols, p)
    st.session_state["scan_result"] = result
    st.session_state["scan_universe_count"] = len(symbols)

if "scan_result" in st.session_state:
    result = st.session_state["scan_result"].copy()
    n = st.session_state.get("scan_universe_count", 0)
    if result.empty:
        st.warning("No usable results returned. Check internet access, Yahoo Finance availability, or try a smaller custom universe.")
    else:
        if not show_watchlist:
            result = result[result.Status != "Watchlist"]
        early = int((result.Status == "Early breakout setup").sum())
        breaking = int(result.Status.str.startswith("Breakout").sum())
        confirmed = int((result.Status == "Confirmed breakout").sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Stocks scanned", n)
        c2.metric("Early setups", early)
        c3.metric("Breakouts", breaking)
        c4.metric("Confirmed", confirmed)

        st.subheader("Top matching stocks")
        min_score = st.slider("Minimum matching score", 0, 100, 50, 5)
        view = result[result["Match score"] >= min_score].copy()
        st.dataframe(view, use_container_width=True, hide_index=True,
                     column_config={
                         "Match score": st.column_config.ProgressColumn("Match score", min_value=0, max_value=100, format="%.1f"),
                         "Distance to resistance %": st.column_config.NumberColumn(format="%.2f%%"),
                         "RS vs NIFTY 20D %": st.column_config.NumberColumn(format="%.2f%%"),
                         "Risk %": st.column_config.NumberColumn(format="%.2f%%"),
                     })
        st.download_button("⬇️ Download scan CSV", view.to_csv(index=False).encode("utf-8"),
                           "indian_breakout_scan.csv", "text/csv")
        with st.expander("How each stock's matching score is calculated"):
            st.markdown("""
            | Component | Weight | What it rewards |
            |---|---:|---|
            | Resistance proximity / break | 20 | Near resistance or a controlled break above it |
            | Volume expansion | 15 | Volume versus the previous 20-session average |
            | Trend strength | 15 | Price above 20/50-day averages, 50-day above 200-day and rising |
            | Base quality | 15 | Tight 10-session consolidation relative to ATR |
            | Relative strength vs NIFTY | 10 | 20-session stock return minus NIFTY 50 return |
            | RSI momentum | 5 | RSI nearer a constructive momentum zone |
            | Risk/reward quality | 10 | ATR risk and limited extension |
            | Liquidity | 10 | Average traded value over 20 sessions |
            | **Total** | **100** | **A ranking score, not a win probability** |
            """)
        st.info("Delivery-volume confirmation is not included: the current Yahoo Finance feed does not reliably provide NSE delivery quantity. Do not treat this score as delivery-confirmed.")
        st.caption("Data source: Yahoo Finance through yfinance; daily data can be delayed, incomplete or unavailable. Confirm signals with your broker/exchange feed before acting. The latest daily candle may still be forming during market hours.")
else:
    st.info("Choose your universe and settings in the sidebar, then run the scan.")
    st.markdown("""
    **Suggested starting settings for swing-trading research**
    - NIFTY F&O universe
    - 55-session resistance
    - Early candidates within 3% below resistance
    - Breakout volume at least 1.5× the previous 20-session average
    - Maximum extension 1.5 ATR
    - Minimum average turnover ₹10 crore

    These are starting parameters to test, not universally optimal thresholds.
    """)

st.divider()
st.caption("Educational research software only. Not investment advice. Scores are heuristic and do not estimate the probability of a profitable trade. Backtest with point-in-time constituents, realistic slippage, taxes, corporate actions and out-of-sample data before relying on any strategy.")
