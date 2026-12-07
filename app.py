import altair as alt
import pandas as pd
import streamlit as st

from main import (
    TICKERS,
    collect_pair_analysis,
    fetch_macro_context,
    fmt_num,
    format_epoch,
)

st.set_page_config(
    page_title="美股 + bStock 長週期左側交易儀表板",
    page_icon="📉",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def load_macro_data() -> dict:
    """快取 5 分鐘的全市場宏觀數據。"""
    return fetch_macro_context()


@st.cache_data(ttl=300, show_spinner=False)
def load_stock_analysis(symbol: str, macro: dict) -> dict:
    """快取 5 分鐘的單一標的完整分析結果。"""
    return collect_pair_analysis(symbol, macro)


def parse_tickers(raw_input: str) -> list[str]:
    """解析使用者輸入的美股代號清單並去重。"""
    seen = set()
    parsed = []
    for item in raw_input.replace("，", ",").split(","):
        sym = item.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            parsed.append(sym)
    return parsed


def render_macro_section(macro: dict) -> None:
    """渲染頂部宏觀長週期環境區塊。"""
    st.subheader(f"🌐 宏觀長週期環境總覽（擷取時間：{macro['fetched_at']} 台北時間）")

    sp = macro["sp500"]
    ndx = macro["ndx"]
    dxy = macro["dxy"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "VIX 恐慌指數",
        fmt_num(macro["vix"], ".2f"),
        f"1年分位 {fmt_num(macro['vix_pct_1y'], '.0f', '%')}",
        delta_color="off",
    )
    c2.metric(
        "10Y 美債殖利率",
        fmt_num(macro["tnx"], ".2f", "%"),
        f"60日 {fmt_num(macro['tnx_chg_60d_bps'], '+.0f', ' bps')}",
        delta_color="inverse",
    )
    c3.metric(
        "殖利率利差 (10Y-2Y)",
        fmt_num(macro["yield_spread"], "+.2f", "%"),
        macro["spread_status"].split("（")[0],
        delta_color="off",
    )
    c4.metric(
        "美元指數 (DXY)",
        fmt_num(dxy["close"], ".2f"),
        f"vs 200MA {fmt_num(dxy['vs_ma200'], '+.2f', '%')}",
        delta_color="inverse",
    )
    c5.metric(
        "S&P 500 (^GSPC)",
        fmt_num(sp["close"], ",.0f"),
        f"vs 200MA {fmt_num(sp['vs_ma200'], '+.2f', '%')}",
    )
    c6.metric(
        "Nasdaq 100 (^NDX)",
        fmt_num(ndx["close"], ",.0f"),
        f"vs 200MA {fmt_num(ndx['vs_ma200'], '+.2f', '%')}",
    )

    st.progress(
        macro["macro_score"] / 20,
        text=(
            f"宏觀環境共振分數：{macro['macro_score']} / 20 分"
            f"（大盤與恐慌 {macro['macro_systemic_score']}/10 + 利率與美元流動性 {macro['macro_liquidity_score']}/10）"
        ),
    )
    if macro["missing"]:
        st.warning(f"宏觀缺失欄位：{', '.join(macro['missing'])}")


def render_overview_section(results: list[dict]) -> None:
    """渲染所有標的評分對比長條圖與排序總表。"""
    st.subheader("📊 全標的左側交易評分總覽（150 分制）")

    sorted_results = sorted(results, key=lambda x: x["total_score"], reverse=True)

    # 1. 堆疊長條圖（依四大模組拆解得分）
    chart_rows = []
    for r in sorted_results:
        sym = r["underlying"]
        chart_rows.extend([
            {"標的": sym, "模組": "A. 基本面 (50)", "分數": r["fund_res"]["subtotal"]},
            {"標的": sym, "模組": "B. 估值安全邊際 (20)", "分數": r["val_res"]["subtotal"]},
            {"標的": sym, "模組": "C. 技術面下修 (60)", "分數": r["tech_res"]["subtotal"]},
            {"標的": sym, "模組": "D. 宏觀共振 (20)", "分數": r["macro_score"]},
        ])

    chart_df = pd.DataFrame(chart_rows)
    order_syms = [r["underlying"] for r in sorted_results]
    bar_chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("sum(分數):Q", title="總綜合分數（滿分 150）", scale=alt.Scale(domain=[0, 150])),
            y=alt.Y("標的:N", sort=order_syms, title=""),
            color=alt.Color("模組:N", title="評分模組"),
            tooltip=["標的", "模組", "分數"],
        )
        .properties(height=max(200, len(sorted_results) * 48))
    )
    st.altair_chart(bar_chart, width="stretch")

    # 2. 綜合比較表
    table_rows = []
    for r in sorted_results:
        tech = r["tech"]
        pe_pct = r["pe_band"]["pe_percentile"]
        table_rows.append({
            "代號": r["underlying"],
            "總分 (/150)": r["total_score"],
            "基本面 (/50)": r["fund_res"]["subtotal"],
            "估值 (/20)": r["val_res"]["subtotal"],
            "技術面 (/60)": r["tech_res"]["subtotal"],
            "宏觀 (/20)": r["macro_score"],
            "美股現價": f"${r['price_stock']:.2f}" if r["price_stock"] is not None else "N/A",
            "52週回撤": fmt_num(tech["dd_1y"], "+.1f", "%", "N/A"),
            "vs 200MA": fmt_num(tech["vs_ma200"], "+.1f", "%", "N/A"),
            "200MA斜率": tech["ma200_trend"],
            "歷史PE分位": fmt_num(pe_pct, ".0f", "%", "N/A"),
            "bStock價差": fmt_num(r["spread_pct"], "+.2f", "%", "未上架"),
            "操作建議": r["guidance"],
        })

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


def render_stock_detail(data: dict) -> None:
    """渲染單一標的詳細卡片、均線走勢圖與四大模組拆解。"""
    sym = data["underlying"]
    tech = data["tech"]
    trends = data["trends"]
    pe_band = data["pe_band"]
    bstock = data["bstock"]
    fund_res = data["fund_res"]
    val_res = data["val_res"]
    tech_res = data["tech_res"]

    st.markdown(f"### 【{sym}】總分 **{data['total_score']} / 150** — {data['guidance']}")

    if data["time_warnings"]:
        st.info(f"⏱️ 時效/流動性提示：{'；'.join(data['time_warnings'])}，價差可能包含休市與流動性折溢價，請勿誤判套利。")

    if trends["value_trap_reasons"]:
        st.error(f"⚠️ 價值陷阱警示：{'、'.join(trends['value_trap_reasons'])}（基本面已扣 {abs(fund_res['trap_penalty'])} 分）")

    if tech_res["falling_knife_warning"]:
        st.warning("⚠️ 200MA 陡峭向下，已觸發左側接刀防呆上限保護，建議放慢分批節奏或等均線走平。")

    # 價格與 bStock 欄位
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        f"{sym} 美股現價",
        f"${data['price_stock']:.2f}" if data["price_stock"] is not None else "N/A",
        f"狀態: {data['market_state']}",
        delta_color="off",
    )
    p2.metric(
        f"{bstock['symbol']} 現價",
        f"${bstock['price']:.2f}" if bstock["available"] else "尚未上架",
        f"24h額 {fmt_num(bstock['quote_volume'], ',.0f', ' U', 'N/A')}" if bstock["available"] else None,
        delta_color="off",
    )
    p3.metric(
        "bStock - 美股價差",
        fmt_num(data["spread_diff"], "+.2f", "", "N/A"),
        fmt_num(data["spread_pct"], "+.2f", "%", "N/A"),
        delta_color="off",
    )
    p4.metric(
        "RSI (14) / 52週回撤",
        fmt_num(tech["rsi"], ".1f", "", "N/A"),
        f"52週 {fmt_num(tech['dd_1y'], '+.1f', '%', 'N/A')}",
        delta_color="off",
    )

    st.caption(
        f"美股正常盤：{format_epoch(data['stock_time_sec'])}"
        + (f" ｜ 盤後：{format_epoch(data['post_time_sec'])}" if data["post_time_sec"] else "")
        + (f" ｜ bStock：{format_epoch(bstock['close_time_sec'])}" if bstock["available"] else "")
    )

    # 股價與 50MA / 200MA 走勢圖
    close_series = data["close_series"]
    if not close_series.empty:
        lookback_opt = st.radio(
            f"{sym} 走勢區間",
            options=["近 1 年", "近 3 年", "近 5 年"],
            index=1,
            horizontal=True,
            key=f"range_{sym}",
        )
        bars_map = {"近 1 年": 252, "近 3 年": 756, "近 5 年": len(close_series)}
        df_chart = pd.DataFrame({
            "收盤價": close_series,
            "50MA": close_series.rolling(50).mean(),
            "200MA": close_series.rolling(200).mean(),
        }).iloc[-bars_map[lookback_opt]:]
        st.line_chart(df_chart, width="stretch")

    # 四大模組明細
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(f"**A. 基本面品質 ({fund_res['subtotal']}/50)**")
        st.progress(fund_res["subtotal"] / 50)
        st.write(f"- TTM FCF：`{fmt_num(data['free_cashflow_b'], '.2f', 'B')}`")
        st.write(
            f"- 多年 FCF 均值：`{fmt_num(trends['fcf_avg_b'], '.2f', 'B')}` "
            f"({trends['fcf_positive_years']}/{trends['fcf_years']} 年為正，{trends['fcf_trend']})"
        )
        st.write(
            f"- 成長性：{trends['rev_years']}年營收 CAGR `{fmt_num(trends['rev_cagr_pct'], '+.1f', '%')}` ｜ "
            f"營收 YoY `{fmt_num(data['rev_growth_pct'], '+.1f', '%')}` ｜ "
            f"獲利 YoY `{fmt_num(data['earn_growth_pct'], '+.1f', '%')}`"
        )
        st.write(
            f"- 安全性：D/E `{fmt_num(data['debt_to_equity'], '.1f', '%')}` ｜ "
            f"ROE `{fmt_num(data['roe_pct'], '.1f', '%')}`"
        )

    with col_b:
        st.markdown(f"**B. 估值安全邊際 ({val_res['subtotal']}/20)**")
        st.progress(val_res["subtotal"] / 20)
        st.write(
            f"- Forward PE：`{fmt_num(data['forward_pe'], '.2f')}` ｜ "
            f"Trailing PE：`{fmt_num(data['trailing_pe'], '.2f')}` ｜ "
            f"PEG：`{fmt_num(data['peg_ratio'], '.2f')}`"
        )
        if pe_band["pe_percentile"] is not None:
            st.write(
                f"- 近 {pe_band['pe_years']} 年 PE 區間：`{fmt_num(pe_band['pe_min'], '.1f')} ~ {fmt_num(pe_band['pe_max'], '.1f')}` "
                f"(中位數 `{fmt_num(pe_band['pe_median'], '.1f')}`)"
            )
            st.write(f"- 目前歷史估值分位：**`{fmt_num(pe_band['pe_percentile'], '.0f', '%')}`**")
        else:
            st.write("- 歷史估值分位：`N/A (歷史 EPS 資料不足)`")

    with col_c:
        st.markdown(f"**C. 技術面下修與防呆 ({tech_res['subtotal']}/60)**")
        st.progress(tech_res["subtotal"] / 60)
        st.write(
            f"- 52週回撤：`{fmt_num(tech['dd_1y'], '+.2f', '%')}` ｜ "
            f"近 {tech['years_span']} 年回撤：`{fmt_num(tech['dd_max'], '+.2f', '%')}`"
        )
        st.write(
            f"- vs 200MA：`{fmt_num(tech['vs_ma200'], '+.2f', '%')}` ｜ "
            f"vs 50MA：`{fmt_num(tech['vs_ma50'], '+.2f', '%')}`"
        )
        st.write(
            f"- 200MA 20日斜率：`{fmt_num(tech['ma200_slope_20d'], '+.2f', '%')}` "
            f"({tech['ma200_trend']})"
        )

    missing_txt = ", ".join(data["missing_fields"]) if data["missing_fields"] else "無（所有欄位皆成功取得）"
    st.caption(f"資料缺失標記：{missing_txt}")


def main() -> None:
    st.title("📉 美股 + bStock 長週期左側交易儀表板")
    st.caption("Git 分支 `feature/gui` 開發版 — 共用 main.py 核心計分邏輯，透過 Streamlit 呈現互動式儀表板")

    with st.sidebar:
        st.header("⚙️ 分析設定")
        default_str = ", ".join(TICKERS)
        raw_tickers = st.text_input("底層美股代號（逗號分隔）", value=default_str)
        selected_tickers = parse_tickers(raw_tickers)

        if st.button("🔄 重新抓取最新報價", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.markdown(
            """
**150 分制評分架構**
- **A. 基本面與價值陷阱**：50 分
- **B. 估值安全邊際**：20 分
- **C. 技術面下修與接刀防呆**：60 分
- **D. 宏觀長週期共振**：20 分
"""
        )

    if not selected_tickers:
        st.warning("請在左側欄輸入至少一個美股代號。")
        return

    with st.spinner("正在載入宏觀長週期環境數據..."):
        macro = load_macro_data()

    render_macro_section(macro)
    st.divider()

    results = []
    progress_bar = st.progress(0, text="正在分析個股數據...")
    for idx, sym in enumerate(selected_tickers, start=1):
        progress_bar.progress(idx / len(selected_tickers), text=f"正在分析 {sym} ({idx}/{len(selected_tickers)})...")
        results.append(load_stock_analysis(sym, macro))
    progress_bar.empty()

    render_overview_section(results)
    st.divider()

    st.subheader("🔍 個股深度明細與均線走勢")
    tabs = st.tabs([f"{r['underlying']} ({r['total_score']}分)" for r in results])
    for tab, res in zip(tabs, results):
        with tab:
            render_stock_detail(res)


if __name__ == "__main__":
    main()
