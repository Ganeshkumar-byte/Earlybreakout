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
