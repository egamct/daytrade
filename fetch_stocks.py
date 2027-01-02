import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import yfinance as yf

JST = timezone(timedelta(hours=9))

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


def calc_rsi(closes, period=14):
    if len(closes) < period + 1:
        return None
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def fetch_market_strong():
    try:
        hist = yf.Ticker("^N225").history(period="5d", interval="1d")
        closes = hist["Close"].dropna()
        if len(closes) >= 2:
            prev_c = float(closes.iloc[-2])
            last_c = float(closes.iloc[-1])
            pct = ((last_c - prev_c) / prev_c) * 100.0 if prev_c else 0.0
            return pct > 0, round(pct, 2)
    except Exception:
        pass
    return False, None


def get_earnings_info(ticker):
    today = datetime.now(JST).date()
    try:
        cal = ticker.calendar
        dates = []
        if isinstance(cal, dict):
            raw = cal.get("Earnings Date") or []
            dates = raw if isinstance(raw, list) else [raw]
        elif hasattr(cal, "empty") and not cal.empty:
            if "Earnings Date" in cal.index:
                val = cal.loc["Earnings Date"].iloc[0]
                dates = [val]
        for d in dates:
            if d is None:
                continue
            dt = d.date() if hasattr(d, "date") else datetime.fromisoformat(str(d)[:10]).date()
            diff = (dt - today).days
            if diff >= -1:
                return dt.isoformat(), diff, (0 <= diff <= 5)
    except Exception:
        pass
    return None, None, False


def fetch_one(item, market_strong):
    code = item["code"]
    sym = f"{code}.T"
    ticker = yf.Ticker(sym)

    hist = ticker.history(period="3mo", interval="1d")
    if hist is None or hist.empty or len(hist) < 6:
        return None

    closes = hist["Close"].dropna()
    highs = hist["High"].dropna()
    lows = hist["Low"].dropna()
    vols = hist["Volume"].dropna()
    if len(closes) < 6 or len(vols) < 2:
        return None

    price = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    change_pct = ((price - prev_close) / prev_close) * 100.0 if prev_close else 0.0

    last_vol = float(vols.iloc[-1])
    avg_vol_20 = float(vols.iloc[-21:-1].mean()) if len(vols) >= 21 else float(vols.iloc[:-1].mean())
    vol_ratio = (last_vol / avg_vol_20) if avg_vol_20 > 0 else None

    turnover_oku = (price * last_vol) / 1e8

    ma5 = float(closes.iloc[-5:].mean())
    ma5_div_pct = ((price - ma5) / ma5) * 100.0 if ma5 else None
    ma5_prev = float(closes.iloc[-6:-1].mean())
    ma5_rising = ma5 > ma5_prev

    rsi_14 = calc_rsi(closes.to_numpy(dtype=float), 14)

    prev_high = float(highs.iloc[-2]) if len(highs) >= 2 else None
    prev_low = float(lows.iloc[-2]) if len(lows) >= 2 else None
    new_high = prev_high is not None and price >= prev_high

    # VWAP近似（5分足が取れれば当日VWAP、なければ直近典型価格）
    vwap = None
    vwap_source = "daily_approx"
    try:
        intra = ticker.history(period="1d", interval="5m")
        if intra is not None and not intra.empty and "Volume" in intra:
            iv = intra["Volume"].to_numpy(dtype=float)
            tp = ((intra["High"] + intra["Low"] + intra["Close"]) / 3.0).to_numpy(dtype=float)
            if iv.sum() > 0:
                vwap = float((tp * iv).sum() / iv.sum())
                vwap_source = "intraday_5m"
    except Exception:
        pass
    if vwap is None:
        vwap = float((highs.iloc[-1] + lows.iloc[-1] + price) / 3.0)

    if price > vwap * 1.002:
        vwap_position = "above"
    elif price < vwap * 0.998:
        vwap_position = "below"
    else:
        vwap_position = "near"

    # 14日平均値幅
    ranges = (highs.iloc[-14:] - lows.iloc[-14:])
    avg_range_jpy = float(ranges.mean()) if len(ranges) else 0.0
    avg_range_pct = (avg_range_jpy / price * 100.0) if price else 0.0

    unit_cost = price * 100.0
    under_100k = unit_cost <= 100_000.0

    per = None
    pbr = None
    sector = "Unknown"
    try:
        info = ticker.info or {}
        per = info.get("trailingPE")
        pbr = info.get("priceToBook")
        sector = info.get("sector") or "Unknown"
    except Exception:
        pass

    earnings_date, earnings_days_left, earnings_warning = get_earnings_info(ticker)

    tags = []
    if vol_ratio is not None and vol_ratio >= 1.5:
        tags.append("volume_surge")
    if ma5_div_pct is not None and ma5_div_pct > 0 and ma5_rising:
        tags.append("uptrend")
    if (rsi_14 is not None and rsi_14 >= 70) or (ma5_div_pct is not None and ma5_div_pct >= 8):
        tags.append("overheated")
    if pbr is not None and pbr < 1.0:
        tags.append("pbr_under_1")
    if turnover_oku >= 5.0:
        tags.append("turnover_5oku_up")

    auto_checks = {
        "vol_surge": bool(vol_ratio is not None and vol_ratio >= 1.5),
        "turnover_up": bool(turnover_oku >= 5.0),
        "new_high": bool(new_high),
        "above_vwap": vwap_position == "above",
        "ma_up": bool(ma5_rising and (ma5_div_pct is None or ma5_div_pct > -1.0)),
        "market_strong": bool(market_strong),
    }
    score_auto_base = sum(1 for v in auto_checks.values() if v)

    return {
        "code": code,
        "name": item["name"],
        "sector": sector,
        "price": round(price, 2),
        "unit_cost": round(unit_cost, 0),
        "under_100k": under_100k,
        "change_pct": round(change_pct, 2),
        "turnover_oku": round(turnover_oku, 2),
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
        "rsi_14": rsi_14,
        "ma5_div_pct": round(ma5_div_pct, 2) if ma5_div_pct is not None else None,
        "per": round(float(per), 1) if isinstance(per, (int, float)) else None,
        "pbr": round(float(pbr), 2) if isinstance(pbr, (int, float)) else None,
        "vwap": round(vwap, 2),
        "vwap_position": vwap_position,
        "vwap_source": vwap_source,
        "prev_high": round(prev_high, 2) if prev_high is not None else None,
        "prev_low": round(prev_low, 2) if prev_low is not None else None,
        "avg_range_jpy": round(avg_range_jpy, 1),
        "avg_range_pct": round(avg_range_pct, 2),
        "take_profit": round(price + avg_range_jpy * 0.7, 1),
        "stop_loss": round(price - avg_range_jpy * 0.4, 1),
        "earnings_date": earnings_date,
        "earnings_days_left": earnings_days_left,
        "earnings_warning": earnings_warning,
        "tags": tags,
        "auto_checks": auto_checks,
        "score_auto_base": score_auto_base,
    }


def _calc_auto_mark(stock: dict) -> str:
    score_auto = int(stock.get("score_auto") or stock.get("score_auto_base") or 0)
    rsi = stock.get("rsi_14")
    earnings_warning = bool(stock.get("earnings_warning"))
    if earnings_warning or (rsi is not None and float(rsi) >= 75):
        return "×"
    if score_auto >= 5:
        return "◎"
    if score_auto == 4:
        return "〇"
    if score_auto == 3:
        return "△"
    return "×"


def save_daily_history(payload: dict) -> Path:
    for s in payload.get("stocks", []):
        s["mark_auto"] = _calc_auto_mark(s)

    jst_now = datetime.now(JST)
    history_date = jst_now.strftime("%Y-%m-%d")
    payload["history_date_jst"] = history_date

    history_dir = Path("history")
    history_dir.mkdir(exist_ok=True)
    out_path = history_dir / f"{history_date}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def main():
    market_strong, nikkei_pct = fetch_market_strong()
    rows = []

    for item in WATCHLIST:
        try:
            row = fetch_one(item, market_strong)
            if row:
                rows.append(row)
        except Exception as e:
            print(f"[WARN] {item['code']} {item['name']}: {e}")
        time.sleep(0.6)

    # ⑨ 同業種（セクター）平均前日比の算出
    sector_sums = {}
    for r in rows:
        sec = r.get("sector") or "Unknown"
        sector_sums.setdefault(sec, []).append(r["change_pct"])

    sector_avg = {
        sec: (sum(vals) / len(vals))
        for sec, vals in sector_sums.items()
        if vals
    }

    for r in rows:
        sec = r.get("sector") or "Unknown"
        avg_chg = sector_avg.get(sec, 0.0)
        sector_up = avg_chg > 0
        r["sector_avg_pct"] = round(avg_chg, 2)
        r["sector_up"] = sector_up
        r["score_auto"] = r["score_auto_base"] + (1 if sector_up else 0)

    payload = {
        "updated_at_jst": datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S JST"),
        "market_strong": market_strong,
        "nikkei_change_pct": nikkei_pct,
        "stocks": rows,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    history_path = save_daily_history(payload)
    print(f"Saved {len(rows)} stocks. History: {history_path}")


if __name__ == "__main__":
    main()