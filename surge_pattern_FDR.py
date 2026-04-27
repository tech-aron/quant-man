"""
Step 1: 급등일 역산 + 전날 패턴 추출 (FinanceDataReader 버전)
- 코스피 + 코스닥 전 종목 대상
- 전일 대비 +10% 이상인 날 = 급등일
- 급등일 전날 데이터를 추출해서 패턴 분석 기반 마련

설치: pip install finance-datareader tqdm pandas
"""

import time
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime
from tqdm import tqdm

# ────────────────────────────────────────────
# 설정값
# ────────────────────────────────────────────
START_DATE      = "2025-01-01"
END_DATE        = datetime.today().strftime("%Y-%m-%d")   # 오늘 자동
SURGE_THRESHOLD = 10.0    # 급등 기준 (%)
SLEEP_SEC       = 0.2     # API 호출 간격
OUTPUT_FILE     = "surge_patterns.csv"

# ────────────────────────────────────────────
# 1. 전 종목 티커 수집 (코스피 + 코스닥)
# ────────────────────────────────────────────
def get_all_tickers() -> list[dict]:
    kospi  = fdr.StockListing("KOSPI")[["Code", "Name"]].copy()
    kosdaq = fdr.StockListing("KOSDAQ")[["Code", "Name"]].copy()

    kospi["market"]  = "KOSPI"
    kosdaq["market"] = "KOSDAQ"

    combined = pd.concat([kospi, kosdaq], ignore_index=True)
    combined.columns = ["ticker", "name", "market"]

    print(f"총 종목 수: 코스피 {len(kospi)}개 / 코스닥 {len(kosdaq)}개 / 합계 {len(combined)}개")
    return combined.to_dict("records")


# ────────────────────────────────────────────
# 2. 종목별 일봉 수집
# ────────────────────────────────────────────
def get_ohlcv(ticker: str) -> pd.DataFrame | None:
    try:
        df = fdr.DataReader(ticker, START_DATE, END_DATE)
        if df is None or df.empty or len(df) < 5:
            return None

        df.index = pd.to_datetime(df.index)
        df.columns = [c.strip() for c in df.columns]

        # 컬럼명 통일
        rename_map = {
            "Open": "시가", "High": "고가", "Low": "저가",
            "Close": "종가", "Volume": "거래량", "Change": "등락률"
        }
        df = df.rename(columns=rename_map)

        # 등락률 없으면 직접 계산
        if "등락률" not in df.columns:
            df["등락률"] = df["종가"].pct_change() * 100

        # FDR Change가 소수 비율(0.03)로 오는 경우 % 변환
        if df["등락률"].abs().max() < 2.0:
            df["등락률"] = df["등락률"] * 100

        return df

    except Exception:
        return None


# ────────────────────────────────────────────
# 3. 급등일 → 전날 패턴 추출
# ────────────────────────────────────────────
def extract_surge_patterns(ticker: str, market: str, name: str) -> list[dict]:
    df = get_ohlcv(ticker)
    if df is None:
        return []

    surge_dates = df[df["등락률"] >= SURGE_THRESHOLD].index

    records = []
    for surge_date in surge_dates:
        pos = df.index.get_loc(surge_date)
        if pos < 2:
            continue

        prev_day  = df.iloc[pos - 1]
        prev2_day = df.iloc[pos - 2]

        # 20일 평균 거래량
        vol_window = df.iloc[max(0, pos - 21):pos]["거래량"]
        avg_vol_20 = vol_window.mean() if len(vol_window) > 0 else None

        # 전날 거래량 배율 (핵심 지표)
        vol_ratio_prev = (
            round(prev_day["거래량"] / avg_vol_20, 2)
            if avg_vol_20 and avg_vol_20 > 0 else None
        )

        # 전전날 대비 거래량 증가율
        vol_ratio_2d = (
            round(prev_day["거래량"] / prev2_day["거래량"], 2)
            if prev2_day["거래량"] > 0 else None
        )

        # 52주 가격 위치 (0% = 52주 저점, 100% = 52주 고점)
        window_52w = df.iloc[max(0, pos - 252):pos]["종가"]
        high_52w   = window_52w.max()
        low_52w    = window_52w.min()
        range_52w  = high_52w - low_52w
        close_pos  = (
            round((prev_day["종가"] - low_52w) / range_52w * 100, 1)
            if range_52w > 0 else None
        )

        # 캔들 형태
        candle_range = prev_day["고가"] - prev_day["저가"]
        if candle_range > 0:
            upper_shadow = round((prev_day["고가"] - prev_day["종가"]) / candle_range * 100, 1)
            body_ratio   = round(abs(prev_day["종가"] - prev_day["시가"]) / candle_range * 100, 1)
        else:
            upper_shadow = body_ratio = 0

        records.append({
            # 기본 정보
            "ticker"          : ticker,
            "name"            : name,
            "market"          : market,
            "surge_date"      : surge_date.strftime("%Y-%m-%d"),
            "surge_pct"       : round(df.iloc[pos]["등락률"], 2),

            # 전날 기본
            "prev_date"       : df.index[pos - 1].strftime("%Y-%m-%d"),
            "prev_close"      : prev_day["종가"],
            "prev_volume"     : int(prev_day["거래량"]),
            "prev_pct"        : round(prev_day["등락률"], 2),

            # 거래량 시그널 (핵심)
            "avg_vol_20d"     : round(avg_vol_20, 0) if avg_vol_20 else None,
            "vol_ratio_prev"  : vol_ratio_prev,   # 전날 거래량 / 20일 평균
            "vol_ratio_2d"    : vol_ratio_2d,      # 전날 / 전전날

            # 52주 위치
            "close_pos_52w"   : close_pos,         # 100에 가까울수록 고점 근처
            "high_52w"        : high_52w,

            # 캔들
            "upper_shadow_pct": upper_shadow,
            "body_ratio_pct"  : body_ratio,

            # 전전날
            "prev2_volume"    : int(prev2_day["거래량"]),
            "prev2_pct"       : round(prev2_day["등락률"], 2),
        })

    return records


# ────────────────────────────────────────────
# 4. 메인
# ────────────────────────────────────────────
def main():
    print(f"분석 기간: {START_DATE} ~ {END_DATE}")
    print(f"급등 기준: +{SURGE_THRESHOLD}% 이상\n")

    tickers = get_all_tickers()
    all_records = []

    for t in tqdm(tickers, desc="종목 처리 중"):
        records = extract_surge_patterns(t["ticker"], t["market"], t["name"])
        all_records.extend(records)
        time.sleep(SLEEP_SEC)

    if not all_records:
        print("수집된 데이터 없음.")
        return

    df_result = pd.DataFrame(all_records)
    df_result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # 간단 요약
    total_days = max((pd.to_datetime(END_DATE) - pd.to_datetime(START_DATE)).days, 1)
    print(f"\n완료! 총 급등 이벤트: {len(df_result)}건")
    print(f"저장 파일: {OUTPUT_FILE}")
    print("\n─────────── 간단 통계 ───────────")
    print(f"하루 평균 급등 종목 수  : {len(df_result) / total_days * 1:.1f}개")
    print(f"전날 거래량 배율 평균   : {df_result['vol_ratio_prev'].mean():.2f}배")
    print(f"전날 52주 위치 평균     : {df_result['close_pos_52w'].mean():.1f}%")
    print(f"전날 평균 등락률        : {df_result['prev_pct'].mean():.2f}%")
    print("─────────────────────────────────")
    print("→ 다음: step2 분석/시각화 코드 실행")


if __name__ == "__main__":
    main()