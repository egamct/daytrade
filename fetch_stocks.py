import json
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

JST = timezone(timedelta(hours=9))

# 10万円以下（100円〜1,000円前後）を想定した初期ウォッチリスト（必要に応じて増減）
WATCHLIST = [
    {"code": "9434", "name": "ソフトバンク"},
    {"code": "5401", "name": "日本製鉄"},
    {"code": "9501", "name": "東京電力HD"},
    {"code": "4582", "name": "シンバイオ製薬"},
    {"code": "6721", "name": "ウインテスト"},
    {"code": "3858", "name": "ユビキタスAI"},
    {"code": "3042", "name": "セキュアヴェイル"},
    {"code": "5240", "name": "monoAI"},
    {"code": "186A", "name": "アストロスケール"},
    {"code": "290A", "name": "Synspective"},
    {"code": "247A", "name": "Aiロボティクス"},
    {"code": "7777", "name": "3Dマトリックス"},
    {"code": "2334", "name": "イオレ"},
    {"code": "402A", "name": "アクセルスペース"},
    {"code": "4598", "name": "DELTA-P"},
    {"code": "3624", "name": "アクセルマーク"},
    {"code": "462A", "name": "FUNDINNO"},
    {"code": "9432", "name": "NTT"},
    {"code": "8604", "name": "野村HD"},
    {"code": "8304", "name": "あおぞら銀行"},
    {"code": "8515", "name": "アイフル"},
    {"code": "9502", "name": "中部電力"},
    {"code": "9503", "name": "関西電力"},
    {"code": "9531", "name": "東京ガス"},
    {"code": "9532", "name": "大阪ガス"},
    {"code": "5406", "name": "神戸製鋼所"},
    {"code": "5713", "name": "住友金属鉱山"},
    {"code": "5020", "name": "ENEOS HD"},
    {"code": "5016", "name": "JX金属"},
    {"code": "7201", "name": "日産自動車"},
    {"code": "7211", "name": "三菱自動車"},
    {"code": "4689", "name": "LINEヤフー"},
    {"code": "4755", "name": "楽天グループ"},
    {"code": "6753", "name": "シャープ"},
    {"code": "8410", "name": "セブン銀行"},
    {"code": "8601", "name": "大和証券G本社"},
    {"code": "9101", "name": "日本郵船"},
    {"code": "9104", "name": "商船三井"},
    {"code": "9107", "name": "川崎汽船"},
    {"code": "4564", "name": "OTS"},
]


def calc_rsi(close: pd.Series, period: int = 14) -> float | None:
    if len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return None if pd.isna(val) else round(float(val), 1)


def calc_intraday_vwap(ticker_obj: yf.Ticker) -> tuple[float | None, str]:
    try:
        intra = ticker_obj.history(period="5d", interval="5m", auto_adjust=False)
        if intra is not None and not intra.empty and {"High", "Low", "Close", "Volume"}.issubset(intra.columns):
            last_date = intra.index[-1].tz_convert(JST).date() if intra.index[-1].tzinfo else intra.index[-1].date()
            day_df = intra[intra.index.map(lambda idx: (idx.tz_convert(JST).date() if idx.tzinfo else idx.date()) == last_date)]
            vol_sum = day_df["Volume"].sum()
            if vol_sum and vol_sum > 0:
                typical = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
                vwap = float((typical * day_df["Volume"]).sum() / vol_sum)
                return round(vwap, 2), "intraday_5m"
    except Exception:
        pass
    return None, "none"


def calc_earnings_info(ticker_obj: yf.Ticker, today_jst) -> tuple[str | None, int | None]:
    try:
        cal = ticker_obj.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            dt_val = cal["Earnings Date"][0]
            dt = pd.to_datetime(dt_val).date()
            days_left = (dt - today_jst).days
            return dt.isoformat(), days_left
        if isinstance(cal, pd.DataFrame) and not cal.empty:
            for col in cal.columns:
                val = cal[col].iloc[0]
                dt = pd.to_datetime(val).date()
                if dt >= today_jst - timedelta(days=1):
                    return dt.isoformat(), (dt - today_jst).days
    except Exception:
        pass
    return None, None


def fetch_one(item: dict, today_jst) -> dict | None:
    code = item["code"]
    symbol = f"{code}.T"
    t = yf.Ticker(symbol)

    hist = t.history(period="3mo", interval="1d", auto_adjust=False)
    if hist is None or hist.empty or len(hist) < 6:
        return None

    hist = hist.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(hist) < 6:
        return None

    close_series = hist["Close"]
    vol_series = hist["Volume"]

    price = float(close_series.iloc[-1])
    prev_close = float(close_series.iloc[-2])
    change_pct = round(((price - prev_close) / prev_close) * 100, 2) if prev_close else 0.0

    prev_high = round(float(hist["High"].iloc[-2]), 2)
    prev_low = round(float(hist["Low"].iloc[-2]), 2)

    volume = int(vol_series.iloc[-1])
    avg_vol_20 = float(vol_series.iloc[-21:-1].mean()) if len(vol_series) >= 21 else float(vol_series.iloc[:-1].mean())
    vol_ratio = round(volume / avg_vol_20, 2) if avg_vol_20 and avg_vol_20 > 0 else None

    turnover_jpy = int(round(price * volume))
    turnover_oku = round(turnover_jpy / 1e8, 2)

    ma5 = float(close_series.iloc[-5:].mean())
    ma5_div_pct = round(((price - ma5) / ma5) * 100, 2) if ma5 else None

    rsi_14 = calc_rsi(close_series, 14)

    # 1日の平均値幅（直近14日 ATR 相当の円ベース・%ベース）
    tr = pd.concat([
        hist["High"] - hist["Low"],
        (hist["High"] - hist["Close"].shift(1)).abs(),
        (hist["Low"] - hist["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    avg_range_jpy = float(tr.iloc[-14:].mean()) if len(tr) >= 14 else float(tr.mean())
    avg_range_pct = (avg_range_jpy / price) * 100 if price else 0.0

    # 利確・損切り目安（平均値幅ベース：例 利確 +0.7ATR / 損切り -0.4ATR）
    take_profit = round(price + avg_range_jpy * 0.7, 1)
    stop_loss = round(max(1.0, price - avg_range_jpy * 0.4), 1)

    # VWAP（5分足優先、不可時は日足典型価格の参考値）
    vwap, vwap_source = calc_intraday_vwap(t)
    if vwap is None:
        typical_last = (float(hist["High"].iloc[-1]) + float(hist["Low"].iloc[-1]) + price) / 3.0
        vwap = round(typical_last, 2)
        vwap_source = "daily_approx"

    if price > vwap * 1.003:
        vwap_position = "above"
    elif price < vwap * 0.997:
        vwap_position = "below"
    else:
        vwap_position = "near"

    # PER / PBR（取得できない場合は None）
    per = None
    pbr = None
    try:
        info = t.fast_info
        _ = info
    except Exception:
        pass
    try:
        info_full = t.info or {}
        raw_per = info_full.get("trailingPE")
        raw_pbr = info_full.get("priceToBook")
        per = round(float(raw_per), 1) if isinstance(raw_per, (int, float)) and raw_per > 0 else None
        pbr = round(float(raw_pbr), 2) if isinstance(raw_pbr, (int, float)) and raw_pbr > 0 else None
    except Exception:
        pass

    earnings_date, earnings_days_left = calc_earnings_info(t, today_jst)
    earnings_warning = earnings_days_left is not None and 0 <= earnings_days_left <= 7

    # 100株単位の概算購入資金（フィルタ用フラグも付与）
    unit_cost = int(round(price * 100))
    under_100k = unit_cost <= 100_000

    # フィルター用タグ
    tags = []
    if vol_ratio is not None and vol_ratio >= 1.8:
        tags.append("volume_surge")
    if ma5_div_pct is not None and ma5_div_pct > 0 and vwap_position == "above":
        tags.append("uptrend")
    if (rsi_14 is not None and rsi_14 >= 70) or (ma5_div_pct is not None and ma5_div_pct >= 8):
        tags.append("overheated")
    if pbr is not None and pbr < 1.0:
        tags.append("pbr_under_1")
    if turnover_oku >= 5.0:
        tags.append("turnover_5oku_up")

    trade_date = hist.index[-1].tz_convert(JST).strftime("%Y-%m-%d") if hist.index[-1].tzinfo else hist.index[-1].strftime("%Y-%m-%d")

    return {
        "code": code,
        "symbol": symbol,
        "name": item["name"],
        "trade_date": trade_date,
        "price": round(price, 1),
        "unit_cost": unit_cost,
        "under_100k": under_100k,
        "change_pct": change_pct,
        "turnover_jpy": turnover_jpy,
        "turnover_oku": turnover_oku,
        "volume": volume,
        "vol_ratio": vol_ratio,
        "rsi_14": rsi_14,
        "ma5_div_pct": ma5_div_pct,
        "per": per,
        "pbr": pbr,
        "earnings_date": earnings_date,
        "earnings_days_left": earnings_days_left,
        "earnings_warning": earnings_warning,
        "avg_range_jpy": round(avg_range_jpy, 1),
        "avg_range_pct": round(avg_range_pct, 2),
        "take_profit": take_profit,
        "stop_loss": stop_loss,
        "vwap": vwap,
        "vwap_source": vwap_source,
        "vwap_position": vwap_position,
        "prev_high": prev_high,
        "prev_low": prev_low,
        "tags": tags,
    }


def main():
    now_jst = datetime.now(JST)
    today_jst = now_jst.date()
    rows = []

    for item in WATCHLIST:
        try:
            row = fetch_one(item, today_jst)
            if row:
                rows.append(row)
        except Exception as e:
            print(f"[WARN] {item['code']} failed: {e}")
        time.sleep(0.6)

    # 売買代金順で初期ソート
    rows.sort(key=lambda r: r.get("turnover_jpy") or 0, reverse=True)

    payload = {
        "updated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M:%S JST"),
        "count": len(rows),
        "stocks": rows,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved data.json with {len(rows)} stocks.")


if __name__ == "__main__":
    main()