"""
오늘 매매 후보 추출기
- 기준일(오늘 -1 거래일)의 데이터로 조건 필터링
- 조건 만족 종목 = 내일 급등 후보
- 오늘 실행하면 → 오늘 장중 급등 여부로 검증 가능

설치: pip install finance-datareader tqdm pandas
"""

import time
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, timedelta
from tqdm import tqdm

# ────────────────────────────────────────────
# 설정값
# ────────────────────────────────────────────
LOOKBACK_DAYS   = 80        # 몇 일치 데이터 로딩 (지표 계산용)
SLEEP_SEC       = 0.15
OUTPUT_FILE     = "candidates_today.csv"

# ── 필터 조건 (조정 가능) ──────────────────
MIN_VOL_RATIO       = 1.5   # 전날 거래량 / 20일 평균 (이상)
MIN_AMOUNT          = 5     # 최소 거래대금 (억원) - 너무 작은 종목 제거
MIN_CLOSE_HIGH_RATIO= 0.90  # 종가/고가 비율 (종가가 고가의 90% 이상 = 강한 마감)
MIN_CONSEC_VOL_DAYS = 2     # 연속 거래량 증가 일수 (이상)
# ──────────────────────────────────────────

# ────────────────────────────────────────────
# 1. 전 종목 티커
# ────────────────────────────────────────────
def get_all_tickers() -> list[dict]:
    kospi  = fdr.StockListing("KOSPI")[["Code", "Name"]].copy()
    kosdaq = fdr.StockListing("KOSDAQ")[["Code", "Name"]].copy()
    kospi["market"]  = "KOSPI"
    kosdaq["market"] = "KOSDAQ"
    combined = pd.concat([kospi, kosdaq], ignore_index=True)
    combined.columns = ["ticker", "name", "market"]
    print(f"총 종목: 코스피 {len(kospi)} / 코스닥 {len(kosdaq)} / 합계 {len(combined)}")
    return combined.to_dict("records")


# ────────────────────────────────────────────
# 2. 종목 데이터 로딩
# ────────────────────────────────────────────
def get_ohlcv(ticker: str) -> pd.DataFrame | None:
    start = (datetime.today() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end   = datetime.today().strftime("%Y-%m-%d")

    try:
        df = fdr.DataReader(ticker, start, end)
        if df is None or df.empty or len(df) < 10:
            return None

        df.index = pd.to_datetime(df.index)
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={
            "Open": "시가", "High": "고가", "Low": "저가",
            "Close": "종가", "Volume": "거래량", "Change": "등락률"
        })

        if "등락률" not in df.columns:
            df["등락률"] = df["종가"].pct_change() * 100
        if df["등락률"].abs().max() < 2.0:
            df["등락률"] = df["등락률"] * 100

        # 거래대금 (억원) = 종가 * 거래량 / 1억
        df["거래대금_억"] = df["종가"] * df["거래량"] / 1e8

        return df

    except Exception:
        return None


# ────────────────────────────────────────────
# 3. 피처 계산
# ────────────────────────────────────────────
def calc_features(df: pd.DataFrame, base_idx: int) -> dict | None:
    """
    base_idx 기준으로 피처 계산
    base_idx = 기준일 (오늘 기준 가장 최근 거래일)
    """
    if base_idx < 5:
        return None

    row  = df.iloc[base_idx]      # 기준일 (전날)
    row2 = df.iloc[base_idx - 1]  # 전전날

    # ── 거래량 배율 ──────────────────────────
    vol_window = df.iloc[max(0, base_idx - 20):base_idx]["거래량"]
    avg_vol_20 = vol_window.mean()
    vol_ratio  = row["거래량"] / avg_vol_20 if avg_vol_20 > 0 else 0

    # ── 거래대금 ─────────────────────────────
    amount_억 = row["거래대금_억"]

    # ── 종가/고가 비율 ────────────────────────
    # 1에 가까울수록 고가 근처에서 마감 = 강한 매수세
    close_high_ratio = row["종가"] / row["고가"] if row["고가"] > 0 else 0

    # ── 연속 거래량 증가 일수 ─────────────────
    consec = 0
    for i in range(base_idx, max(0, base_idx - 10), -1):
        if i == 0:
            break
        if df.iloc[i]["거래량"] > df.iloc[i - 1]["거래량"]:
            consec += 1
        else:
            break

    # ── 최근 20일 고점 돌파 여부 ──────────────
    high_20d = df.iloc[max(0, base_idx - 20):base_idx]["고가"].max()
    broke_high = row["고가"] >= high_20d  # True면 신고점 돌파

    # ── 52주 위치 ────────────────────────────
    window_52w = df.iloc[max(0, base_idx - 252):base_idx]["종가"]
    h52, l52   = window_52w.max(), window_52w.min()
    pos_52w    = round((row["종가"] - l52) / (h52 - l52) * 100, 1) if h52 > l52 else None

    # ── 전날 캔들 특성 ────────────────────────
    candle_range = row["고가"] - row["저가"]
    body_ratio   = round(abs(row["종가"] - row["시가"]) / candle_range * 100, 1) if candle_range > 0 else 0
    upper_shadow = round((row["고가"] - row["종가"]) / candle_range * 100, 1) if candle_range > 0 else 0

    # ── 전날 vs 전전날 거래량 비율 ───────────
    vol_ratio_2d = round(row["거래량"] / row2["거래량"], 2) if row2["거래량"] > 0 else None

    return {
        "base_date"         : df.index[base_idx].strftime("%Y-%m-%d"),
        "prev_close"        : row["종가"],
        "prev_pct"          : round(row["등락률"], 2),
        "prev_volume"       : int(row["거래량"]),
        "avg_vol_20d"       : round(avg_vol_20, 0),

        # 핵심 신호
        "vol_ratio"         : round(vol_ratio, 2),      # 거래량 배율 ★
        "amount_억"         : round(amount_억, 1),      # 거래대금 ★
        "close_high_ratio"  : round(close_high_ratio, 3), # 종가/고가 ★
        "consec_vol_days"   : consec,                   # 연속 거래량 증가 ★
        "broke_20d_high"    : broke_high,               # 20일 고점 돌파 ★

        # 보조 지표
        "pos_52w"           : pos_52w,
        "body_ratio"        : body_ratio,
        "upper_shadow"      : upper_shadow,
        "vol_ratio_2d"      : vol_ratio_2d,
        "prev2_pct"         : round(row2["등락률"], 2),
    }


# ────────────────────────────────────────────
# 4. 조건 필터링 + 점수화
# ────────────────────────────────────────────
def score_candidate(feat: dict) -> int:
    """
    조건 만족 개수를 점수로 환산 (최대 5점)
    점수 높을수록 강한 후보
    """
    score = 0
    if feat["vol_ratio"]        >= MIN_VOL_RATIO:        score += 1
    if feat["amount_억"]        >= MIN_AMOUNT:           score += 1
    if feat["close_high_ratio"] >= MIN_CLOSE_HIGH_RATIO: score += 1
    if feat["consec_vol_days"]  >= MIN_CONSEC_VOL_DAYS:  score += 1
    if feat["broke_20d_high"]:                           score += 1
    return score


# ────────────────────────────────────────────
# 5. 메인
# ────────────────────────────────────────────
def main():
    today     = datetime.today()
    print(f"실행일: {today.strftime('%Y-%m-%d')}")
    print(f"기준일: 가장 최근 거래일 데이터 기준\n")

    tickers = get_all_tickers()
    results = []

    for t in tqdm(tickers, desc="종목 스캔 중"):
        df = get_ohlcv(t["ticker"])
        if df is None or len(df) < 5:
            time.sleep(SLEEP_SEC)
            continue

        # 기준일 = 데이터의 마지막 행 (가장 최근 거래일)
        base_idx = len(df) - 1
        feat = calc_features(df, base_idx)
        if feat is None:
            time.sleep(SLEEP_SEC)
            continue

        score = score_candidate(feat)

        results.append({
            "ticker"  : t["ticker"],
            "name"    : t["name"],
            "market"  : t["market"],
            "score"   : score,
            **feat
        })

        time.sleep(SLEEP_SEC)

    if not results:
        print("결과 없음.")
        return

    df_result = pd.DataFrame(results)

    # 점수 3점 이상만 후보로
    candidates = df_result[df_result["score"] >= 3].sort_values(
        ["score", "vol_ratio"], ascending=False
    ).reset_index(drop=True)

    df_result.to_csv("all_scores_today.csv", index=False, encoding="utf-8-sig")
    candidates.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\n완료! 전체 종목: {len(df_result)}개")
    print(f"후보 종목 (3점 이상): {len(candidates)}개")
    print(f"저장: {OUTPUT_FILE} / all_scores_today.csv")

    print("\n─────────── 상위 20개 후보 ───────────")
    cols = ["ticker", "name", "market", "score", "vol_ratio", "amount_억",
            "close_high_ratio", "consec_vol_days", "broke_20d_high", "pos_52w"]
    print(candidates[cols].head(20).to_string(index=False))
    print("──────────────────────────────────────")
    print("\n→ 오늘 장중에 실제로 급등하는지 확인하여 조건 검증!")


if __name__ == "__main__":
    main()