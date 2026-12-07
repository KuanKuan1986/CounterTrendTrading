from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 要分析的底層美股清單
TICKERS = ['COST', 'AAPL', 'MSFT', 'GOOGL', 'META']

# 時區設定（用於美股與 bStock 報價時間差比對）
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
NY_TZ = ZoneInfo("America/New_York")

# Binance 公開行情端點（優先使用純行情端點，避免美國雲端主機在 import 階段被 ping 擋下）
BINANCE_TICKER_ENDPOINTS = (
    "https://data-api.binance.vision/api/v3/ticker/24hr",
    "https://api.binance.com/api/v3/ticker/24hr",
)


def get_bstock_symbol(underlying: str) -> str:
    """產生對應的 bStock 交易對，例如 MSFT → MSFTBUSDT、AAPL → AAPLBUSDT"""
    return f"{underlying}BUSDT"


def safe_float(value) -> float | None:
    """安全轉為 float；缺失、NaN 或無限大時回傳 None，不使用假預設值。"""
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        num = float(value)
        if not np.isfinite(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def fmt_num(value: float | None, fmt: str = ".2f", suffix: str = "", missing_text: str = "N/A (資料缺失)") -> str:
    """格式化數值；若為 None 則明確標示資料缺失。"""
    if value is None:
        return missing_text
    return f"{value:{fmt}}{suffix}"


def format_epoch(epoch_sec: float | int | None) -> str:
    """將 Unix 秒級時間戳記轉為台北與美東時間字串。"""
    if epoch_sec is None:
        return "未知"
    dt_utc = datetime.fromtimestamp(float(epoch_sec), tz=timezone.utc)
    dt_tpe = dt_utc.astimezone(TAIPEI_TZ)
    dt_ny = dt_utc.astimezone(NY_TZ)
    return f"{dt_tpe.strftime('%Y-%m-%d %H:%M')} 台北 / {dt_ny.strftime('%H:%M')} 美東"


def extract_close_series(df: pd.DataFrame, symbol: str) -> pd.Series:
    """從 yf.download 回傳的 DataFrame（相容單層或 MultiIndex）取出乾淨的 Close 序列。"""
    if df is None or df.empty:
        return pd.Series(dtype=float)

    close_data = df['Close'] if 'Close' in df.columns else df
    if isinstance(close_data, pd.DataFrame):
        if symbol not in close_data.columns:
            return pd.Series(dtype=float)
        series = close_data[symbol]
    else:
        series = close_data

    series = pd.to_numeric(series, errors='coerce').dropna()
    if series.index.tz is not None:
        series = series.tz_localize(None)
    return series.sort_index()


def calculate_rsi(series: pd.Series, period: int = 14) -> float | None:
    """計算 RSI（簡單移動平均版本）；資料不足時回傳 None。"""
    if len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return safe_float(rsi.iloc[-1])


def classify_ma200_slope(slope_20d: float | None) -> str:
    """依據 200MA 近 20 日變化率判斷均線趨勢，防止自由落體接刀。"""
    if slope_20d is None:
        return "資料不足"
    if slope_20d > 0.5:
        return "向上（多頭結構）"
    if slope_20d >= -0.5:
        return "走平 / 築底期"
    if slope_20d >= -2.0:
        return "緩步向下（需留意節奏）"
    return "陡峭向下（接刀風險高）"


def compute_price_structure(close_series: pd.Series) -> dict:
    """計算多週期回落深度、50MA / 200MA 乖離、與 200MA 斜率。"""
    result = {
        "close": None,
        "high_1y": None,
        "dd_1y": None,
        "high_max": None,
        "dd_max": None,
        "years_span": 0.0,
        "ma50": None,
        "vs_ma50": None,
        "ma200": None,
        "vs_ma200": None,
        "ma50_vs_ma200": None,
        "ma200_slope_20d": None,
        "ma200_slope_60d": None,
        "ma200_trend": "資料不足",
        "rsi": None,
    }
    if close_series.empty or len(close_series) < 30:
        return result

    close = safe_float(close_series.iloc[-1])
    if close is None or close <= 0:
        return result
    result["close"] = close

    span_days = (close_series.index[-1] - close_series.index[0]).days
    result["years_span"] = round(span_days / 365.25, 1)

    # 1 年 (252 交易日) 與多年度高點回撤
    lookback_1y = min(252, len(close_series))
    high_1y = safe_float(close_series.iloc[-lookback_1y:].max())
    high_max = safe_float(close_series.max())
    result["high_1y"] = high_1y
    result["high_max"] = high_max
    if high_1y and high_1y > 0:
        result["dd_1y"] = (close / high_1y - 1) * 100
    if high_max and high_max > 0:
        result["dd_max"] = (close / high_max - 1) * 100

    # 50MA
    if len(close_series) >= 50:
        ma50 = safe_float(close_series.rolling(window=50, min_periods=50).mean().iloc[-1])
        result["ma50"] = ma50
        if ma50 and ma50 > 0:
            result["vs_ma50"] = (close / ma50 - 1) * 100

    # 200MA 與本身斜率
    if len(close_series) >= 200:
        ma200_series = close_series.rolling(window=200, min_periods=200).mean().dropna()
        if not ma200_series.empty:
            ma200 = safe_float(ma200_series.iloc[-1])
            result["ma200"] = ma200
            if ma200 and ma200 > 0:
                result["vs_ma200"] = (close / ma200 - 1) * 100
                if result["ma50"] is not None:
                    result["ma50_vs_ma200"] = (result["ma50"] / ma200 - 1) * 100

            if len(ma200_series) > 20:
                prev_20 = safe_float(ma200_series.iloc[-21])
                if prev_20 and prev_20 > 0 and ma200 is not None:
                    result["ma200_slope_20d"] = (ma200 / prev_20 - 1) * 100
            if len(ma200_series) > 60:
                prev_60 = safe_float(ma200_series.iloc[-61])
                if prev_60 and prev_60 > 0 and ma200 is not None:
                    result["ma200_slope_60d"] = (ma200 / prev_60 - 1) * 100

            result["ma200_trend"] = classify_ma200_slope(result["ma200_slope_20d"])

    result["rsi"] = calculate_rsi(close_series)
    return result


def fetch_macro_context() -> dict:
    """在迴圈外一次性抓取長週期宏觀環境數據（VIX、美債殖利率與利差、美元指數、大盤位置）。"""
    macro_symbols = ['^VIX', '^TNX', '2YY=F', '^IRX', 'DX-Y.NYB', '^GSPC', '^NDX']
    now_tpe = datetime.now(TAIPEI_TZ).strftime('%Y-%m-%d %H:%M')
    missing = []

    try:
        raw = yf.download(macro_symbols, period="2y", progress=False, auto_adjust=True)
    except Exception as e:
        print(f"[宏觀數據] 下載失敗: {e}")
        raw = pd.DataFrame()

    vix_s = extract_close_series(raw, '^VIX')
    tnx_s = extract_close_series(raw, '^TNX')
    two_y_s = extract_close_series(raw, '2YY=F')
    irx_s = extract_close_series(raw, '^IRX')
    dxy_s = extract_close_series(raw, 'DX-Y.NYB')
    sp500_s = extract_close_series(raw, '^GSPC')
    ndx_s = extract_close_series(raw, '^NDX')

    # 1. VIX
    vix = safe_float(vix_s.iloc[-1]) if not vix_s.empty else None
    vix_pct_1y = None
    if vix is not None and len(vix_s) >= 20:
        lookback = vix_s.iloc[-min(252, len(vix_s)):]
        vix_pct_1y = float((lookback <= vix).mean() * 100)
    else:
        missing.append("^VIX")

    # 2. 美國公債殖利率 & 殖利率曲線
    tnx = safe_float(tnx_s.iloc[-1]) if not tnx_s.empty else None
    tnx_chg_60d_bps = None
    tnx_vs_ma200 = None
    if tnx is not None:
        if len(tnx_s) > 60:
            prev_tnx = safe_float(tnx_s.iloc[-61])
            if prev_tnx is not None:
                tnx_chg_60d_bps = (tnx - prev_tnx) * 100
        if len(tnx_s) >= 200:
            tnx_ma200 = safe_float(tnx_s.rolling(200).mean().iloc[-1])
            if tnx_ma200:
                tnx_vs_ma200 = tnx - tnx_ma200
    else:
        missing.append("^TNX (10Y殖利率)")

    short_yield = safe_float(two_y_s.iloc[-1]) if not two_y_s.empty else None
    short_yield_label = "2Y (2YY=F)"
    if short_yield is None and not irx_s.empty:
        short_yield = safe_float(irx_s.iloc[-1])
        short_yield_label = "3M (^IRX 替代)"
    if short_yield is None:
        missing.append("短端美債殖利率 (2YY=F/^IRX)")

    yield_spread = (tnx - short_yield) if (tnx is not None and short_yield is not None) else None
    if yield_spread is None:
        spread_status = "無法計算"
    elif yield_spread < 0:
        spread_status = "倒掛 (< 0%，緊縮訊號)"
    elif yield_spread <= 0.30:
        spread_status = "低平 / 剛結束倒掛 (0~0.3%)"
    else:
        spread_status = "正斜率 (> 0.3%)"

    # 3. 美元指數
    dxy_struct = compute_price_structure(dxy_s)
    dxy_chg_20d = None
    if dxy_struct["close"] is not None and len(dxy_s) > 20:
        prev_dxy = safe_float(dxy_s.iloc[-21])
        if prev_dxy and prev_dxy > 0:
            dxy_chg_20d = (dxy_struct["close"] / prev_dxy - 1) * 100
    else:
        missing.append("DX-Y.NYB (美元指數)")

    # 4. 大盤長線位置 (S&P 500 & Nasdaq 100)
    sp500_struct = compute_price_structure(sp500_s)
    ndx_struct = compute_price_structure(ndx_s)
    if sp500_struct["close"] is None:
        missing.append("^GSPC (S&P 500)")
    if ndx_struct["close"] is None:
        missing.append("^NDX (Nasdaq 100)")

    # 5. 計算宏觀環境分數 (滿分 20 分)
    # 5a. 大盤系統性回撤與恐慌共振 (0~10 分)
    vix_macro_pts = 0
    if vix is not None:
        vix_macro_pts = 5 if vix > 30 else 4 if vix > 25 else 2 if vix > 20 else 0

    index_dd_pts = 0
    market_dds = [x for x in (sp500_struct["dd_1y"], ndx_struct["dd_1y"]) if x is not None]
    market_vs_mas = [x for x in (sp500_struct["vs_ma200"], ndx_struct["vs_ma200"]) if x is not None]
    worst_mkt_dd = min(market_dds) if market_dds else None
    worst_mkt_ma = min(market_vs_mas) if market_vs_mas else None
    if worst_mkt_dd is not None and worst_mkt_ma is not None:
        if worst_mkt_dd <= -15 and worst_mkt_ma < -5:
            index_dd_pts = 5
        elif worst_mkt_dd <= -10 or worst_mkt_ma < 0:
            index_dd_pts = 3
        elif worst_mkt_dd <= -5:
            index_dd_pts = 1

    macro_systemic_score = vix_macro_pts + index_dd_pts

    # 5b. 利率與美元流動性環境 (0~10 分)
    rate_pts = 0
    if tnx_chg_60d_bps is not None:
        if tnx_chg_60d_bps <= -25 or (tnx_vs_ma200 is not None and tnx_vs_ma200 < -0.15):
            rate_pts = 4  # 殖利率回落，折現率壓力減輕
        elif tnx_chg_60d_bps <= 15:
            rate_pts = 2  # 利率高檔走平
        else:
            rate_pts = 0  # 殖利率仍在走升壓估值

    spread_pts = 0
    if yield_spread is not None:
        spread_pts = 2 if yield_spread > 0.30 else 1 if yield_spread >= 0 else 0

    dxy_pts = 0
    if dxy_struct["vs_ma200"] is not None:
        if dxy_struct["vs_ma200"] < -0.5 or (dxy_chg_20d is not None and dxy_chg_20d <= -1.0):
            dxy_pts = 4  # 美元走弱、流動性轉鬆
        elif dxy_struct["vs_ma200"] <= 1.5:
            dxy_pts = 2  # 美元中性震盪
        else:
            dxy_pts = 0  # 美元強勢緊縮

    macro_liquidity_score = rate_pts + spread_pts + dxy_pts

    return {
        "fetched_at": now_tpe,
        "missing": missing,
        "vix": vix,
        "vix_pct_1y": vix_pct_1y,
        "tnx": tnx,
        "tnx_chg_60d_bps": tnx_chg_60d_bps,
        "tnx_vs_ma200": tnx_vs_ma200,
        "short_yield": short_yield,
        "short_yield_label": short_yield_label,
        "yield_spread": yield_spread,
        "spread_status": spread_status,
        "dxy": dxy_struct,
        "dxy_chg_20d": dxy_chg_20d,
        "sp500": sp500_struct,
        "ndx": ndx_struct,
        "macro_systemic_score": macro_systemic_score,
        "macro_liquidity_score": macro_liquidity_score,
        "macro_score": macro_systemic_score + macro_liquidity_score,
    }


def format_macro_banner(macro: dict) -> str:
    """格式化全市場共用的宏觀長週期環境總覽。"""
    sp = macro["sp500"]
    ndx = macro["ndx"]
    dxy = macro["dxy"]
    missing_note = ", ".join(macro["missing"]) if macro["missing"] else "無"

    return f"""
===============================================================================================
【宏觀長週期環境總覽】（資料擷取時間：{macro['fetched_at']} 台北時間）
===============================================================================================
  VIX 恐慌指數        : {fmt_num(macro['vix'], '.2f')}  (近1年分位: {fmt_num(macro['vix_pct_1y'], '.0f', '%')})
  美國 10 年期公債    : {fmt_num(macro['tnx'], '.2f', '%')}  (60日變化: {fmt_num(macro['tnx_chg_60d_bps'], '+.0f', ' bps')} | vs 200MA: {fmt_num(macro['tnx_vs_ma200'], '+.2f', ' 百分點')})
  殖利率曲線利差      : {fmt_num(macro['yield_spread'], '+.2f', '%')}  [10Y - {macro['short_yield_label']}: {macro['spread_status']}]
  美元指數 (DXY)      : {fmt_num(dxy['close'], '.2f')}  (vs 200MA: {fmt_num(dxy['vs_ma200'], '+.2f', '%')} | 20日變化: {fmt_num(macro['dxy_chg_20d'], '+.2f', '%')})
  S&P 500 (^GSPC)     : {fmt_num(sp['close'], ',.2f')}  (52週回撤: {fmt_num(sp['dd_1y'], '+.2f', '%')} | vs 200MA: {fmt_num(sp['vs_ma200'], '+.2f', '%')} | 200MA: {sp['ma200_trend']})
  Nasdaq 100 (^NDX)   : {fmt_num(ndx['close'], ',.2f')}  (52週回撤: {fmt_num(ndx['dd_1y'], '+.2f', '%')} | vs 200MA: {fmt_num(ndx['vs_ma200'], '+.2f', '%')} | 200MA: {ndx['ma200_trend']})
  宏觀環境共振分數    : {macro['macro_score']}/20  (大盤/恐慌 {macro['macro_systemic_score']}/10 + 利率/美元流動性 {macro['macro_liquidity_score']}/10)
  宏觀缺失欄位        : {missing_note}
"""


def analyze_financial_trends(stock: yf.Ticker | None, info: dict) -> dict:
    """從年度財報取得多年度 FCF、營收 CAGR 與 EPS 歷史，避免單季財報失真與價值陷阱。"""
    trends = {
        "fcf_years": 0,
        "fcf_positive_years": 0,
        "fcf_latest_b": None,
        "fcf_avg_b": None,
        "fcf_trend": "資料缺失",
        "rev_years": 0,
        "rev_cagr_pct": None,
        "rev_positive_years": 0,
        "ann_eps": pd.Series(dtype=float),
        "value_trap_reasons": [],
    }
    if stock is None:
        return trends

    # 1. 多年度自由現金流 (Cash Flow)
    try:
        cf = stock.cashflow
        if cf is not None and not cf.empty and 'Free Cash Flow' in cf.index:
            fcf_s = pd.to_numeric(cf.loc['Free Cash Flow'], errors='coerce').dropna().sort_index()
            if not fcf_s.empty:
                fcf_b = fcf_s / 1_000_000_000
                trends["fcf_years"] = len(fcf_b)
                trends["fcf_positive_years"] = int((fcf_b > 0).sum())
                trends["fcf_latest_b"] = safe_float(fcf_b.iloc[-1])
                trends["fcf_avg_b"] = safe_float(fcf_b.mean())

                if trends["fcf_positive_years"] == trends["fcf_years"]:
                    if len(fcf_b) >= 2 and fcf_b.iloc[-1] >= fcf_b.iloc[-2] * 0.9:
                        trends["fcf_trend"] = "連續為正且穩定擴張"
                    else:
                        trends["fcf_trend"] = "維持正數但近期略有回落"
                elif trends["fcf_latest_b"] is not None and trends["fcf_latest_b"] <= 0:
                    trends["fcf_trend"] = "最近年度轉為負現金流"
                    trends["value_trap_reasons"].append("年度自由現金流轉負")
                else:
                    trends["fcf_trend"] = "多年度出現虧損或波動"
    except Exception:
        pass

    # 2. 多年度營收與 Diluted EPS (Income Statement)
    try:
        inc = stock.income_stmt
        if inc is not None and not inc.empty:
            if 'Total Revenue' in inc.index:
                rev_s = pd.to_numeric(inc.loc['Total Revenue'], errors='coerce').dropna().sort_index()
                trends["rev_years"] = len(rev_s)
                if len(rev_s) >= 2:
                    rev_growths = rev_s.pct_change().dropna()
                    trends["rev_positive_years"] = int((rev_growths > 0).sum())
                    first_rev = safe_float(rev_s.iloc[0])
                    last_rev = safe_float(rev_s.iloc[-1])
                    n_periods = len(rev_s) - 1
                    if first_rev and last_rev and first_rev > 0 and last_rev > 0 and n_periods > 0:
                        trends["rev_cagr_pct"] = ((last_rev / first_rev) ** (1 / n_periods) - 1) * 100

            if 'Diluted EPS' in inc.index:
                eps_s = pd.to_numeric(inc.loc['Diluted EPS'], errors='coerce').dropna().sort_index()
                if eps_s.index.tz is not None:
                    eps_s = eps_s.tz_localize(None)
                trends["ann_eps"] = eps_s
    except Exception:
        pass

    # 3. 檢查單期成長與長線營收趨勢是否構成價值陷阱
    rev_g = safe_float(info.get('revenueGrowth'))
    earn_g = safe_float(info.get('earningsGrowth'))
    if rev_g is not None and earn_g is not None and rev_g < -0.05 and earn_g < -0.15:
        trends["value_trap_reasons"].append("單季營收與獲利同步衰退")
    if trends["rev_cagr_pct"] is not None and trends["rev_cagr_pct"] < 0:
        trends["value_trap_reasons"].append("多年度營收呈負成長")

    return trends


def estimate_historical_pe_band(
    close_series: pd.Series,
    ann_eps: pd.Series,
    trailing_pe: float | None,
    trailing_eps: float | None,
) -> dict:
    """用多年期年度 EPS 與 5 年每日收盤價估算近 3~4 年歷史本益比區間與目前分位。"""
    band = {
        "pe_current": trailing_pe,
        "pe_min": None,
        "pe_median": None,
        "pe_max": None,
        "pe_percentile": None,
        "pe_years": 0.0,
    }
    if close_series.empty or ann_eps.empty:
        return band

    # 將每個交易日對應到所屬會計年度（或最新已知 EPS）
    eps_dates = ann_eps.index.sort_values()
    earliest_start = eps_dates[0] - pd.Timedelta(days=366)
    valid_close = close_series[close_series.index >= earliest_start]
    if len(valid_close) < 120:
        return band

    daily_eps = pd.Series(index=valid_close.index, dtype=float)
    for dt in valid_close.index:
        idx = eps_dates.searchsorted(dt, side='left')
        if idx < len(eps_dates):
            daily_eps.loc[dt] = float(ann_eps.iloc[idx])
        else:
            # 最新會計年度之後的交易日優先用 TTM EPS，否則沿用最後一年年度 EPS
            fallback_eps = trailing_eps if (trailing_eps is not None and trailing_eps > 0) else float(ann_eps.iloc[-1])
            daily_eps.loc[dt] = fallback_eps

    valid_mask = daily_eps > 0
    if valid_mask.sum() < 120:
        return band

    hist_pe = (valid_close[valid_mask] / daily_eps[valid_mask])
    hist_pe = hist_pe[(hist_pe > 0) & (hist_pe < 150)].dropna()
    if len(hist_pe) < 120:
        return band

    current_pe = trailing_pe
    if current_pe is None:
        latest_eps = trailing_eps if (trailing_eps is not None and trailing_eps > 0) else safe_float(ann_eps.iloc[-1])
        latest_close = safe_float(valid_close.iloc[-1])
        if latest_eps and latest_eps > 0 and latest_close:
            current_pe = latest_close / latest_eps

    if current_pe is None or current_pe <= 0:
        return band

    band["pe_current"] = current_pe
    band["pe_min"] = safe_float(hist_pe.min())
    band["pe_median"] = safe_float(hist_pe.median())
    band["pe_max"] = safe_float(hist_pe.max())
    band["pe_percentile"] = float((hist_pe <= current_pe).mean() * 100)
    band["pe_years"] = round((hist_pe.index[-1] - hist_pe.index[0]).days / 365.25, 1)
    return band


def fetch_bstock_quote(underlying: str) -> dict:
    """抓取 Binance bStock 報價、24h 成交額與時間戳記（公開 REST 行情，不依賴啟動 ping）。"""
    symbol = get_bstock_symbol(underlying)
    quote = {
        "symbol": symbol,
        "available": False,
        "price": None,
        "quote_volume": None,
        "close_time_sec": None,
    }
    for url in BINANCE_TICKER_ENDPOINTS:
        try:
            resp = requests.get(url, params={"symbol": symbol}, timeout=6)
            if resp.status_code == 200:
                ticker = resp.json()
                price = safe_float(ticker.get('lastPrice'))
                if price is not None and price > 0:
                    quote["available"] = True
                    quote["price"] = price
                    quote["quote_volume"] = safe_float(ticker.get('quoteVolume'))
                    close_ms = safe_float(ticker.get('closeTime'))
                    if close_ms is not None:
                        quote["close_time_sec"] = close_ms / 1000.0
                return quote
            # 400 代表此交易對尚未上架，無須再嘗試備援端點
            if resp.status_code == 400:
                return quote
        except Exception:
            continue
    return quote


def score_fundamentals(
    free_cashflow_b: float | None,
    roe_pct: float | None,
    debt_to_equity: float | None,
    revenue_growth_pct: float | None,
    earnings_growth_pct: float | None,
    trends: dict,
) -> dict:
    """模組 A：基本面品質與價值陷阱檢驗（滿分 50 分）。"""
    # 1. 自由現金流規模與多年穩定度 (20 分)
    # 同時參考 TTM FCF 與多年度 FCF 均值，避免單期資本支出高峰過度扭曲長期造血能力
    fcf_avg = trends["fcf_avg_b"]
    if free_cashflow_b is not None and fcf_avg is not None:
        fcf_ref = 0.5 * max(0.0, free_cashflow_b) + 0.5 * max(0.0, fcf_avg)
    else:
        fcf_ref = free_cashflow_b if free_cashflow_b is not None else trends["fcf_latest_b"]
    fcf_scale_pts = min(12, max(0, int(fcf_ref * 0.4))) if (fcf_ref is not None and fcf_ref > 0) else 0
    fcf_stab_pts = 0
    if trends["fcf_years"] > 0:
        pos_ratio = trends["fcf_positive_years"] / trends["fcf_years"]
        fcf_stab_pts = 8 if pos_ratio == 1.0 else 5 if pos_ratio >= 0.75 else 2 if pos_ratio >= 0.5 else 0
    fcf_score = fcf_scale_pts + fcf_stab_pts

    # 2. 長線營收與獲利成長 (15 分)
    rev_cagr = trends["rev_cagr_pct"]
    cagr_pts = 0
    if rev_cagr is not None:
        cagr_pts = 8 if rev_cagr >= 12 else 6 if rev_cagr >= 7 else 3 if rev_cagr >= 2 else 0

    yoy_pts = 0
    if revenue_growth_pct is not None:
        yoy_pts += 4 if revenue_growth_pct >= 10 else 2 if revenue_growth_pct >= 3 else 0
    if earnings_growth_pct is not None:
        yoy_pts += 3 if earnings_growth_pct >= 10 else 1 if earnings_growth_pct >= 0 else 0
    growth_score = min(15, cagr_pts + yoy_pts)

    # 3. 財務安全性 (15 分；資料缺失不給假分)
    de_pts = 0
    if debt_to_equity is not None:
        de_pts = 8 if debt_to_equity < 50 else 5 if debt_to_equity < 100 else 2 if debt_to_equity < 150 else 0

    roe_pts = 0
    if roe_pct is not None:
        roe_pts = 7 if roe_pct >= 25 else 5 if roe_pct >= 15 else 2 if roe_pct >= 8 else 0
    safety_score = de_pts + roe_pts

    # 4. 價值陷阱扣分防呆
    trap_penalty = -10 if trends["value_trap_reasons"] else 0
    subtotal = max(0, fcf_score + growth_score + safety_score + trap_penalty)

    return {
        "fcf_score": fcf_score,
        "growth_score": growth_score,
        "safety_score": safety_score,
        "trap_penalty": trap_penalty,
        "subtotal": subtotal,
    }


def score_valuation(
    forward_pe: float | None,
    trailing_pe: float | None,
    pe_band: dict,
) -> dict:
    """模組 B：估值安全邊際（滿分 20 分，納入了 Forward PE 與自身歷史 PE 分位）。"""
    # 1. Forward PE 水準與獲利改善預期 (10 分)
    fpe_pts = 0
    if forward_pe is not None and forward_pe > 0:
        fpe_pts = 8 if forward_pe <= 16 else 6 if forward_pe <= 22 else 4 if forward_pe <= 28 else 2 if forward_pe <= 35 else 0
        if trailing_pe is not None and trailing_pe > 0 and forward_pe < trailing_pe * 0.9:
            fpe_pts = min(10, fpe_pts + 2)

    # 2. 相對自身 3~4 年歷史本益比區間分位 (10 分)
    hist_pts = 0
    pct = pe_band["pe_percentile"]
    if pct is not None:
        hist_pts = 10 if pct <= 20 else 7 if pct <= 35 else 4 if pct <= 50 else 1 if pct <= 65 else 0

    return {
        "fpe_pts": fpe_pts,
        "hist_pts": hist_pts,
        "subtotal": fpe_pts + hist_pts,
    }


def score_technicals(tech: dict) -> dict:
    """模組 C：極端下修與 200MA 斜率接刀防呆（滿分 60 分）。"""
    # 1. 多週期回落深度 (25 分)：同時考量 52 週回撤與多年期高點回撤
    dd_1y = tech["dd_1y"]
    dd_max = tech["dd_max"]
    dd_1y_pts = 0
    if dd_1y is not None:
        dd_1y_pts = 15 if dd_1y <= -30 else 12 if dd_1y <= -25 else 9 if dd_1y <= -20 else 5 if dd_1y <= -15 else 2 if dd_1y <= -10 else 0

    dd_max_pts = 0
    if dd_max is not None:
        dd_max_pts = 10 if dd_max <= -35 else 8 if dd_max <= -25 else 5 if dd_max <= -15 else 0
    dd_score = dd_1y_pts + dd_max_pts

    # 2. 200MA 乖離 + 200MA 斜率防呆 (20 分)
    vs_ma200 = tech["vs_ma200"]
    slope_20d = tech["ma200_slope_20d"]
    ma_dev_pts = 0
    if vs_ma200 is not None:
        ma_dev_pts = 15 if vs_ma200 <= -15 else 11 if vs_ma200 <= -10 else 6 if vs_ma200 <= -5 else 0

    # 防呆機制：200MA 陡峭向下時限制乖離分數上限，避免在自由落體時一次打完子彈
    slope_pts = 0
    falling_knife_warning = False
    if slope_20d is not None:
        if slope_20d >= -0.5:
            # 200MA 已走平或向上，左側勝率較佳
            slope_pts = 5 if (vs_ma200 is not None and vs_ma200 < 0) else 2
        elif slope_20d >= -2.0:
            slope_pts = 1
        else:
            # 陡峭向下：觸發接刀防呆，乖離分數最多只給一半
            falling_knife_warning = True
            ma_dev_pts = min(ma_dev_pts, 7)

    ma_score = ma_dev_pts + slope_pts

    # 3. RSI (14) 超賣 (15 分)
    rsi = tech["rsi"]
    rsi_score = 0
    if rsi is not None:
        rsi_score = 15 if rsi <= 30 else 11 if rsi <= 35 else 6 if rsi <= 45 else 2 if rsi <= 50 else 0

    return {
        "dd_score": dd_score,
        "ma_score": ma_score,
        "rsi_score": rsi_score,
        "falling_knife_warning": falling_knife_warning,
        "subtotal": dd_score + ma_score + rsi_score,
    }


def determine_action_guidance(
    total_score: int,
    fund_res: dict,
    tech_res: dict,
    trends: dict,
    tech: dict,
    macro: dict,
) -> str:
    """綜合分數、價值陷阱與 200MA 斜率給出左側分批節奏建議。"""
    if trends["value_trap_reasons"]:
        return f"⚠️ 價值陷阱警示（{'、'.join(trends['value_trap_reasons'])}）— 建議先釐清護城河變化，暫緩左側接刀"
    if tech_res["falling_knife_warning"] and total_score >= 70:
        return "🟡 進入下修區但 200MA 仍陡峭向下 — 避免單筆重倉接刀，宜拉寬分批間距或等均線走平"

    # 區分「系統性下修」vs「個股單兵回檔」
    sp_vs_ma = macro["sp500"]["vs_ma200"]
    stock_dd = tech["dd_1y"]
    solo_drop_note = ""
    if sp_vs_ma is not None and stock_dd is not None and sp_vs_ma > 3.0 and stock_dd <= -20.0:
        solo_drop_note = "（注意：大盤仍處 200MA 上方，屬個股單兵修正，需留意基本面事件）"

    if total_score >= 95 and fund_res["subtotal"] >= 32:
        return f"🟢 長週期左側核心觀察 / 可執行分批左側承接{solo_drop_note}"
    if total_score >= 75:
        return f"🟡 具初步左側性價比，可小額分批試單並保留子彈{solo_drop_note}"
    if total_score >= 55:
        return f"⚪ 中性區間 / 下修幅度或估值安全邊際尚不足，建議續抱觀察{solo_drop_note}"
    return f"🔴 非左側買點（處於高檔、估值偏貴或動能過熱），建議耐心等待回撤{solo_drop_note}"


def collect_pair_analysis(underlying: str, macro: dict) -> dict:
    """分析單一底層美股 + 對應 bStock，回傳供 CLI 與 GUI 共用的結構化分析資料。"""
    missing_fields = []

    # ========== 1. 底層美股基本面與市場狀態 ==========
    stock = None
    info = {}
    try:
        stock = yf.Ticker(underlying)
        info = stock.info or {}
    except Exception as e:
        print(f"[{underlying}] 美股 info 取得失敗: {e}")
        missing_fields.append("yfinance info (基本面全部缺失)")

    price_stock = safe_float(info.get('currentPrice') or info.get('regularMarketPrice'))
    forward_pe = safe_float(info.get('forwardPE'))
    trailing_pe = safe_float(info.get('trailingPE'))
    trailing_eps = safe_float(info.get('trailingEps'))
    peg_ratio = safe_float(info.get('pegRatio') or info.get('trailingPegRatio'))
    roe_raw = safe_float(info.get('returnOnEquity'))
    roe_pct = roe_raw * 100 if roe_raw is not None else None
    debt_to_equity = safe_float(info.get('debtToEquity'))
    rev_g_raw = safe_float(info.get('revenueGrowth'))
    rev_growth_pct = rev_g_raw * 100 if rev_g_raw is not None else None
    earn_g_raw = safe_float(info.get('earningsGrowth'))
    earn_growth_pct = earn_g_raw * 100 if earn_g_raw is not None else None
    fcf_raw = safe_float(info.get('freeCashflow'))
    free_cashflow_b = fcf_raw / 1_000_000_000 if fcf_raw is not None else None

    for label, val in [
        ("forwardPE", forward_pe),
        ("trailingPE", trailing_pe),
        ("ROE", roe_pct),
        ("debtToEquity", debt_to_equity),
        ("revenueGrowth", rev_growth_pct),
        ("earningsGrowth", earn_growth_pct),
        ("freeCashflow", free_cashflow_b),
    ]:
        if val is None:
            missing_fields.append(label)

    # 美股交易時段與時間戳記
    market_state = info.get('marketState') or 'UNKNOWN'
    stock_time_sec = safe_float(info.get('regularMarketTime'))
    post_time_sec = safe_float(info.get('postMarketTime'))

    # ========== 2. 5 年歷史行情與技術結構 ==========
    close_series = pd.Series(dtype=float)
    try:
        hist = stock.history(period="5y") if stock else pd.DataFrame()
        if hist is not None and not hist.empty and 'Close' in hist.columns:
            close_series = pd.to_numeric(hist['Close'], errors='coerce').dropna()
            if close_series.index.tz is not None:
                close_series = close_series.tz_localize(None)
            close_series = close_series.sort_index()
        else:
            missing_fields.append("5年歷史股價")
    except Exception as e:
        print(f"[{underlying}] 歷史股價取得失敗: {e}")
        missing_fields.append("5年歷史股價")

    tech = compute_price_structure(close_series)
    if price_stock is None and tech["close"] is not None:
        price_stock = tech["close"]
    if price_stock is None:
        missing_fields.append("美股現價")

    # ========== 3. 多年度基本面趨勢 & 歷史 PE 分位 ==========
    trends = analyze_financial_trends(stock, info)
    if trends["fcf_years"] == 0:
        missing_fields.append("多年期 Cash Flow 財報")
    if trends["rev_years"] == 0:
        missing_fields.append("多年期 Income Statement 財報")

    pe_band = estimate_historical_pe_band(close_series, trends["ann_eps"], trailing_pe, trailing_eps)
    if pe_band["pe_percentile"] is None:
        missing_fields.append("歷史本益比分位")

    # ========== 4. bStock 報價與時間差 / 市場休市檢查 ==========
    bstock = fetch_bstock_quote(underlying)
    spread_diff = None
    spread_pct = None
    time_warnings = []
    if bstock["available"] and price_stock is not None and price_stock > 0:
        spread_diff = bstock["price"] - price_stock
        spread_pct = (spread_diff / price_stock) * 100
        if market_state != "REGULAR":
            time_warnings.append(f"美股目前狀態為 {market_state}（非正常盤中）")
        if stock_time_sec is not None and bstock["close_time_sec"] is not None:
            gap_mins = abs(bstock["close_time_sec"] - stock_time_sec) / 60.0
            if gap_mins > 15:
                time_warnings.append(f"與美股正常盤收盤價時間相差 {gap_mins / 60:.1f} 小時")

    # ========== 5. 四大模組計分（總分 150 分）==========
    fund_res = score_fundamentals(
        free_cashflow_b, roe_pct, debt_to_equity, rev_growth_pct, earn_growth_pct, trends
    )
    val_res = score_valuation(forward_pe, trailing_pe, pe_band)
    tech_res = score_technicals(tech)
    macro_score = macro["macro_score"]

    total_score = fund_res["subtotal"] + val_res["subtotal"] + tech_res["subtotal"] + macro_score
    guidance = determine_action_guidance(total_score, fund_res, tech_res, trends, tech, macro)

    return {
        "underlying": underlying,
        "missing_fields": missing_fields,
        "price_stock": price_stock,
        "market_state": market_state,
        "stock_time_sec": stock_time_sec,
        "post_time_sec": post_time_sec,
        "close_series": close_series,
        "forward_pe": forward_pe,
        "trailing_pe": trailing_pe,
        "peg_ratio": peg_ratio,
        "roe_pct": roe_pct,
        "debt_to_equity": debt_to_equity,
        "rev_growth_pct": rev_growth_pct,
        "earn_growth_pct": earn_growth_pct,
        "free_cashflow_b": free_cashflow_b,
        "tech": tech,
        "trends": trends,
        "pe_band": pe_band,
        "bstock": bstock,
        "spread_diff": spread_diff,
        "spread_pct": spread_pct,
        "time_warnings": time_warnings,
        "fund_res": fund_res,
        "val_res": val_res,
        "tech_res": tech_res,
        "macro_score": macro_score,
        "total_score": total_score,
        "guidance": guidance,
    }


def format_pair_report(data: dict, macro: dict) -> str:
    """將結構化分析結果格式化為純文字終端報告。"""
    underlying = data["underlying"]
    price_stock = data["price_stock"]
    bstock = data["bstock"]
    close_series = data["close_series"]
    tech = data["tech"]
    trends = data["trends"]
    pe_band = data["pe_band"]
    fund_res = data["fund_res"]
    val_res = data["val_res"]
    tech_res = data["tech_res"]

    spread_line = "N/A"
    time_gap_note = ""
    if bstock["available"] and data["spread_diff"] is not None:
        vol_str = fmt_num(bstock["quote_volume"], ",.0f", " USDT") if bstock["quote_volume"] is not None else "N/A"
        spread_line = f"{data['spread_diff']:+.2f} ({data['spread_pct']:+.2f}%) | 24h成交額: {vol_str}"
        if data["time_warnings"]:
            time_gap_note = f"\n   ⚠️ 時效/流動性提示 : {'；'.join(data['time_warnings'])}，價差可能包含休市與流動性折溢價，勿誤判套利。"

    last_bar_str = close_series.index[-1].strftime('%Y-%m-%d') if not close_series.empty else "N/A"
    bstock_price_str = (
        f"${bstock['price']:.2f}  (Binance {bstock['symbol']} | 更新: {format_epoch(bstock['close_time_sec'])})"
        if bstock["available"]
        else f"目前無此代幣或尚未上架 ({bstock['symbol']})"
    )
    post_note = f" | 盤後更新: {format_epoch(data['post_time_sec'])}" if data["post_time_sec"] else ""
    pe_range_str = (
        f"近{pe_band['pe_years']}年區間 {fmt_num(pe_band['pe_min'], '.1f')}~{fmt_num(pe_band['pe_max'], '.1f')} "
        f"(中位數 {fmt_num(pe_band['pe_median'], '.1f')} | 目前分位 {fmt_num(pe_band['pe_percentile'], '.0f', '%')})"
        if pe_band["pe_percentile"] is not None
        else "N/A (歷史 EPS 資料不足)"
    )
    missing_summary = ", ".join(data["missing_fields"]) if data["missing_fields"] else "無（所有欄位皆成功取得）"

    return f"""
===============================================================================================
【{underlying}】長週期左側交易 + bStock 整合分析
===============================================================================================
【價格與時效比較】
   美股現價          : {fmt_num(price_stock, '.2f', '') if price_stock is None else f'${price_stock:.2f}'}  (yfinance | 狀態: {data['market_state']} | 最後日K: {last_bar_str})
   美股正常盤時間    : {format_epoch(data['stock_time_sec'])}{post_note}
   bStock 現價       : {bstock_price_str}
   價差 (bStock-美股): {spread_line}{time_gap_note}

【A. 基本面品質與價值陷阱檢驗】（{fund_res['subtotal']}/50 分）
   TTM FCF / 多年穩定度  : {fmt_num(data['free_cashflow_b'], '.2f', 'B')} | 多年FCF均值: {fmt_num(trends['fcf_avg_b'], '.2f', 'B')} ({trends['fcf_positive_years']}/{trends['fcf_years']} 年為正, {trends['fcf_trend']}) -> {fund_res['fcf_score']}/20
   成長性 (多年度與單期) : {trends['rev_years']}年營收CAGR {fmt_num(trends['rev_cagr_pct'], '+.1f', '%')} | 近期營收YoY {fmt_num(data['rev_growth_pct'], '+.1f', '%')} | 獲利YoY {fmt_num(data['earn_growth_pct'], '+.1f', '%')} -> {fund_res['growth_score']}/15
   財務安全 (D/E與ROE)   : 負債權益比 {fmt_num(data['debt_to_equity'], '.1f', '%')} | ROE {fmt_num(data['roe_pct'], '.1f', '%')} -> {fund_res['safety_score']}/15
   價值陷阱檢查          : {'⚠️ ' + '、'.join(trends['value_trap_reasons']) + f" (扣 {abs(fund_res['trap_penalty'])} 分)" if trends['value_trap_reasons'] else '通過（無明顯價值陷阱訊號）'}

【B. 估值安全邊際】（{val_res['subtotal']}/20 分）
   Forward / Trailing PE : Forward PE {fmt_num(data['forward_pe'], '.2f')} | Trailing PE {fmt_num(data['trailing_pe'], '.2f')} | PEG {fmt_num(data['peg_ratio'], '.2f')} -> {val_res['fpe_pts']}/10
   歷史估值水位          : {pe_range_str} -> {val_res['hist_pts']}/10

【C. 技術面下修與接刀防呆】（{tech_res['subtotal']}/60 分）
   多週期回撤深度        : 52週高點回落 {fmt_num(tech['dd_1y'], '+.2f', '%')} | 近{tech['years_span']}年高點回落 {fmt_num(tech['dd_max'], '+.2f', '%')} -> {tech_res['dd_score']}/25
   均線結構與斜率        : vs 200MA {fmt_num(tech['vs_ma200'], '+.2f', '%')} | vs 50MA {fmt_num(tech['vs_ma50'], '+.2f', '%')} | 50MA vs 200MA {fmt_num(tech['ma50_vs_ma200'], '+.2f', '%')}
   200MA 斜率防呆        : 20日斜率 {fmt_num(tech['ma200_slope_20d'], '+.2f', '%')} (60日 {fmt_num(tech['ma200_slope_60d'], '+.2f', '%')}) [{tech['ma200_trend']}] -> {tech_res['ma_score']}/20{' (⚠️ 已觸發接刀分數上限保護)' if tech_res['falling_knife_warning'] else ''}
   RSI (14) 超賣         : {fmt_num(tech['rsi'], '.1f')} -> {tech_res['rsi_score']}/15

【D. 宏觀長週期共振】（{data['macro_score']}/20 分，共用全市場指標）
   大盤與恐慌 {macro['macro_systemic_score']}/10 + 利率與美元流動性 {macro['macro_liquidity_score']}/10

【總綜合分數】: {data['total_score']} / 150 分
【操作建議】  : {data['guidance']}
【資料缺失標記】: {missing_summary}
"""


def analyze_pair(underlying: str, macro: dict) -> str:
    """分析單一底層美股 + 對應 bStock，並結合共用宏觀環境產出完整報告。"""
    data = collect_pair_analysis(underlying, macro)
    return format_pair_report(data, macro)


def main():
    print("=" * 80)
    print("開始執行 美股 + bStock 整合分析（長週期左側交易強化版）")
    print("=" * 80)

    print("\n正在一次性取得全市場宏觀環境數據（VIX、殖利率曲線、美元指數、S&P500、NDX）...")
    macro = fetch_macro_context()
    print(format_macro_banner(macro))

    reports = []
    for t in TICKERS:
        print(f"正在分析 {t} ...")
        reports.append(analyze_pair(t, macro))

    print("\n" + "\n".join(reports))
    print("\n分析完成。")


if __name__ == "__main__":
    main()
