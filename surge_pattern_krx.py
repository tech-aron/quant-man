"""
Step 1: 급등일 역산 + 전날 패턴 추출
- 코스피 + 코스닥 전 종목 대상
- 전일 대비 +10% 이상인 날 = 급등일
- 급등일 전날 데이터를 추출해서 패턴 분석 기반 마련
"""

import time
import pandas as pd
from pykrx import stock
from datetime import datetime, timedelta
from tqdm import tqdm  # pip install tqdm

# ────────────────────────────────────────────
# 설정값 (여기만 수정하면 됨)
# ────────────────────────────────────────────
START_DATE = "20250101"   # 분석 시작일
END_DATE   = "20260427"   # 분석 종료일  ← 오늘 날짜로 바꿔도 됨
SURGE_THRESHOLD = 10.0    # 급등 기준 (%)
MIN_MARKET_CAP  = 500     # 최소 시총 (억원) - 작전주 필터링
SLEEP_SEC = 0.3           # API 호출 간격 (너무 빠르면 KRX 차단됨)

OUTPUT_FILE = "/output/surge_patterns.csv"

# ────────────────────────────────────────────
# 1. 전 종목 티커 수집 (코스피 + 코스닥)
# ────────────────────────────────────────────
def get_all_tickers():
    kospi  = stock.get_market_ticker_list(market="KOSPI")
    kosdaq = stock.get_market_ticker_list(market="KOSDAQ")
    
    all_tickers = []
    for t in kospi:
        all_tickers.append({"ticker": t, "market": "KOSPI"})
    for t in kosdaq:
        all_tickers.append({"ticker": t, "market": "KOSDAQ"})
    
    print(f"총 종목 수: 코스피 {len(kospi)}개 / 코스닥 {len(kosdaq)}개 / 합계 {len(all_tickers)}개")
    return all_tickers


# ────────────────────────────────────────────
# 2. 종목별 일봉 데이터 수집 + 급등일 추출
# ────────────────────────────────────────────
def get_ohlcv(ticker: str) -> pd.DataFrame:
    """
    반환 컬럼: 시가, 고가, 저가, 종가, 거래량, 거래대금, 등락률
    """
    try:
        df = stock.get_market_ohlcv(START_DATE, END_DATE, ticker)
        if df.empty:
            return None
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        return df
    except Exception:
        return None


def extract_surge_patterns(ticker: str, market: str, name: str) -> list[dict]:
    """
    급등일을 찾고, 그 '전날'의 데이터를 레코드로 반환
    """
    df = get_ohlcv(ticker)
    if df is None or len(df) < 5:
        return []

    # 등락률 컬럼 이름 확인 후 통일
    # pykrx 버전마다 '등락률' 또는 '변동률' 다를 수 있음
    pct_col = None
    for col in df.columns:
        if "등락" in col or "변동" in col:
            pct_col = col
            break

    if pct_col is None:
        # 직접 계산
        df["pct"] = df["종가"].pct_change() * 100
        pct_col = "pct"

    # 급등일 인덱스 추출
    surge_dates = df[df[pct_col] >= SURGE_THRESHOLD].index

    records = []
    for surge_date in surge_dates:
        # 급등일의 위치(정수 인덱스)
        pos = df.index.get_loc(surge_date)
        if pos < 2:  # 전날/전전날 데이터가 없으면 스킵
            continue

        prev_day   = df.iloc[pos - 1]   # 급등 전날
        prev2_day  = df.iloc[pos - 2]   # 급등 전전날

        # ── 거래량 관련 지표 ──
        # 최근 20일 평균 거래량 (급등일 제외)
        vol_window = df.iloc[max(0, pos - 21):pos]["거래량"]
        avg_vol_20 = vol_window.mean() if len(vol_window) > 0 else None

        # 전날 거래량 비율
        vol_ratio_prev = (prev_day["거래량"] / avg_vol_20) if avg_vol_20 and avg_vol_20 > 0 else None

        # ── 종가 위치 지표 ──
        # 52주(약 252거래일) 고점/저점 기준 전날 종가 위치
        window_52w = df.iloc[max(0, pos - 252):pos]["종가"]
        high_52w   = window_52w.max()
        low_52w    = window_52w.min()
        range_52w  = high_52w - low_52w
        close_pos  = ((prev_day["종가"] - low_52w) / range_52w * 100) if range_52w > 0 else None  # 0~100%

        # ── 당일(전날) 캔들 특성 ──
        # 윗꼬리 비율, 아랫꼬리 비율
        candle_range = prev_day["고가"] - prev_day["저가"]
        upper_shadow = (prev_day["고가"] - prev_day["종가"]) / candle_range * 100 if candle_range > 0 else 0
        lower_shadow = (prev_day["종가"] - prev_day["저가"]) / candle_range * 100 if candle_range > 0 else 0  # 양봉 기준
        body_ratio   = abs(prev_day["종가"] - prev_day["시가"]) / candle_range * 100 if candle_range > 0 else 0

        # 전날 등락률
        prev_pct = prev_day[pct_col]

        record = {
            # 기본 정보
            "ticker"          : ticker,
            "name"            : name,
            "market"          : market,
            "surge_date"      : surge_date.strftime("%Y-%m-%d"),
            "surge_pct"       : round(df.iloc[pos][pct_col], 2),

            # 급등 전날 기본 지표
            "prev_close"      : prev_day["종가"],
            "prev_volume"     : prev_day["거래량"],
            "prev_pct"        : round(prev_pct, 2),

            # 거래량 시그널
            "avg_vol_20d"     : round(avg_vol_20, 0) if avg_vol_20 else None,
            "vol_ratio_prev"  : round(vol_ratio_prev, 2) if vol_ratio_prev else None,  # 전날 거래량이 20일 평균의 몇 배?

            # 전전날 대비 거래량 증가율
            "vol_ratio_2d"    : round(prev_day["거래량"] / prev2_day["거래량"], 2) if prev2_day["거래량"] > 0 else None,

            # 52주 가격 위치 (높을수록 고점 근처)
            "close_pos_52w"   : round(close_pos, 1) if close_pos is not None else None,
            "high_52w"        : high_52w,

            # 캔들 특성
            "upper_shadow_pct": round(upper_shadow, 1),
            "lower_shadow_pct": round(lower_shadow, 1),
            "body_ratio_pct"  : round(body_ratio, 1),

            # 급등 2일 전 거래량
            "prev2_volume"    : prev2_day["거래량"],
            "prev2_pct"       : round(prev2_day[pct_col], 2),
        }
        records.append(record)

    return records


# ────────────────────────────────────────────
# 3. 메인 실행
# ────────────────────────────────────────────
def main():
    print(f"분석 기간: {START_DATE} ~ {END_DATE}")
    print(f"급등 기준: +{SURGE_THRESHOLD}% 이상\n")

    tickers = get_all_tickers()

    # 종목명 미리 조회 (당일 기준 - 종목명은 크게 안 바뀜)
    name_map = {}
    for t_info in tickers:
        try:
            n = stock.get_market_ticker_name(t_info["ticker"])
            name_map[t_info["ticker"]] = n
        except Exception:
            name_map[t_info["ticker"]] = ""

    all_records = []
    failed = []

    for t_info in tqdm(tickers, desc="종목 처리 중"):
        ticker = t_info["ticker"]
        market = t_info["market"]
        name   = name_map.get(ticker, "")

        records = extract_surge_patterns(ticker, market, name)
        all_records.extend(records)

        time.sleep(SLEEP_SEC)  # KRX API 부하 방지

    # ── 결과 저장 ──
    if not all_records:
        print("수집된 데이터 없음. 날짜 범위나 네트워크 확인 필요.")
        return

    df_result = pd.DataFrame(all_records)
    df_result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\n완료! 총 급등 이벤트: {len(df_result)}건")
    print(f"저장 파일: {OUTPUT_FILE}")

    # ── 간단 요약 출력 ──
    print("\n────────────────────────────")
    print("[ 간단 통계 ]")
    print(f"급등 전날 평균 거래량 배율: {df_result['vol_ratio_prev'].mean():.2f}배")
    print(f"급등 전날 52주 고점 대비 위치 평균: {df_result['close_pos_52w'].mean():.1f}%")
    print(f"급등 전날 평균 등락률: {df_result['prev_pct'].mean():.2f}%")
    print(f"급등 전전날 평균 등락률: {df_result['prev2_pct'].mean():.2f}%")
    print("────────────────────────────")
    print("\n이제 step2 분석 코드로 넘어가면 됩니다.")


if __name__ == "__main__":
    main()