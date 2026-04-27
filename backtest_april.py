"""
4월 자체 검증 백테스트
- 4월 매 거래일마다 "전날까지 데이터"로 후보 추출
- 다음날 실제로 얼마나 올랐는지 측정
- 승률 / 평균 수익률 / 점수별 분포 출력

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
BACKTEST_START  = "2026-04-01"
BACKTEST_END    = "2026-04-25"   # 마지막 검증일 (다음날 수익 확인 가능한 마지막 날)
DATA_START      = "2025-12-01"   # 지표 계산용 과거 데이터 시작 (충분히 넉넉하게)
SURGE_THRESHOLD = 10.0           # 급등 기준 (%)
MIN_SCORE       = 3              # 후보 최소 점수
SLEEP_SEC       = 0.15

# 필터 조건 (step2와 동일하게 유지)
MIN_VOL_RATIO        = 1.5
MIN_AMOUNT           = 5
MIN_CLOSE_HIGH_RATIO = 0.90
MIN_CONSEC_VOL_DAYS  = 2

OUTPUT_FILE = "backtest_april.csv"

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
# 2. 종목 전체 데이터 로딩 (1회만)
# ────────────────────────────────────────────
def get_ohlcv(ticker: str) -> pd.DataFrame | None:
    try:
        df = fdr.DataReader(ticker, DATA_START, BACKTEST_END)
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

        df["거래대금_억"] = df["종가"] * df["거래량"] / 1e8
        return df

    except Exception:
        return None


# ────────────────────────────────────────────
# 3. 피처 계산 (특정 인덱스 기준)
# ────────────────────────────────────────────
def calc_features(df: pd.DataFrame, base_idx: int) -> dict | None:
    if base_idx < 5:
        return None

    row  = df.iloc[base_idx]
    row2 = df.iloc[base_idx - 1]

    # 거래량 배율
    vol_window = df.iloc[max(0, base_idx - 20):base_idx]["거래량"]
    avg_vol_20 = vol_window.mean()
    vol_ratio  = row["거래량"] / avg_vol_20 if avg_vol_20 > 0 else 0

    # 거래대금
    amount_억 = row["거래대금_억"]

    # 종가/고가 비율
    close_high_ratio = row["종가"] / row["고가"] if row["고가"] > 0 else 0

    # 연속 거래량 증가 일수
    consec = 0
    for i in range(base_idx, max(0, base_idx - 10), -1):
        if i == 0:
            break
        if df.iloc[i]["거래량"] > df.iloc[i - 1]["거래량"]:
            consec += 1
        else:
            break

    # 20일 고점 돌파
    high_20d   = df.iloc[max(0, base_idx - 20):base_idx]["고가"].max()
    broke_high = row["고가"] >= high_20d

    # 52주 위치
    w52   = df.iloc[max(0, base_idx - 252):base_idx]["종가"]
    h52, l52 = w52.max(), w52.min()
    pos_52w  = round((row["종가"] - l52) / (h52 - l52) * 100, 1) if h52 > l52 else None

    return {
        "prev_close"        : row["종가"],
        "prev_pct"          : round(row["등락률"], 2),
        "vol_ratio"         : round(vol_ratio, 2),
        "amount_억"         : round(amount_억, 1),
        "close_high_ratio"  : round(close_high_ratio, 3),
        "consec_vol_days"   : consec,
        "broke_20d_high"    : broke_high,
        "pos_52w"           : pos_52w,
        "vol_ratio_2d"      : round(row["거래량"] / row2["거래량"], 2) if row2["거래량"] > 0 else None,
    }


def score_candidate(feat: dict) -> int:
    score = 0
    if feat["vol_ratio"]        >= MIN_VOL_RATIO:        score += 1
    if feat["amount_억"]        >= MIN_AMOUNT:           score += 1
    if feat["close_high_ratio"] >= MIN_CLOSE_HIGH_RATIO: score += 1
    if feat["consec_vol_days"]  >= MIN_CONSEC_VOL_DAYS:  score += 1
    if feat["broke_20d_high"]:                           score += 1
    return score


# ────────────────────────────────────────────
# 4. 백테스트 메인
# ────────────────────────────────────────────
def main():
    print(f"백테스트 기간: {BACKTEST_START} ~ {BACKTEST_END}")
    print(f"급등 기준: +{SURGE_THRESHOLD}%\n")

    tickers = get_all_tickers()

    # 백테스트 거래일 목록 생성
    # FDR로 코스피 지수 날짜 가져와서 실제 거래일만 추출
    idx_df  = fdr.DataReader("KS11", BACKTEST_START, BACKTEST_END)
    trading_days = pd.to_datetime(idx_df.index).tolist()
    print(f"백테스트 거래일: {[d.strftime('%m/%d') for d in trading_days]}\n")

    # ── 종목별 전체 데이터 로딩 (1회) ──────────
    print("전체 종목 데이터 로딩 중... (약 10~15분)")
    stock_data = {}
    for t in tqdm(tickers, desc="데이터 로딩"):
        df = get_ohlcv(t["ticker"])
        if df is not None:
            stock_data[t["ticker"]] = {
                "df"    : df,
                "name"  : t["name"],
                "market": t["market"],
            }
        time.sleep(SLEEP_SEC)

    print(f"\n로딩 완료: {len(stock_data)}개 종목\n")

    # ── 날짜별 백테스트 ────────────────────────
    all_records = []

    for i, signal_day in enumerate(trading_days):
        # 다음 거래일이 있어야 수익 측정 가능
        if i + 1 >= len(trading_days):
            continue

        next_day = trading_days[i + 1]
        signal_str = signal_day.strftime("%Y-%m-%d")
        next_str   = next_day.strftime("%Y-%m-%d")

        day_records = []

        for ticker, info in stock_data.items():
            df = info["df"]

            # signal_day 인덱스 찾기
            if signal_day not in df.index:
                continue
            base_idx = df.index.get_loc(signal_day)

            feat = calc_features(df, base_idx)
            if feat is None:
                continue

            score = score_candidate(feat)

            # 다음날 수익률 측정
            if next_day not in df.index:
                continue
            next_idx  = df.index.get_loc(next_day)
            next_row  = df.iloc[next_idx]

            # 시초가 매수 → 종가 매도 기준 수익률
            next_open  = next_row["시가"]
            next_close = next_row["종가"]
            ret_open_close = round((next_close - next_open) / next_open * 100, 2) if next_open > 0 else None

            # 전일 종가 → 다음날 종가 기준 수익률
            ret_close_close = round(next_row["등락률"], 2)

            # 급등 여부 (다음날 +10% 이상)
            is_surge = next_row["등락률"] >= SURGE_THRESHOLD

            day_records.append({
                "signal_date"     : signal_str,
                "target_date"     : next_str,
                "ticker"          : ticker,
                "name"            : info["name"],
                "market"          : info["market"],
                "score"           : score,
                **feat,
                "next_open"       : next_open,
                "next_close"      : next_close,
                "ret_open_close"  : ret_open_close,    # 시초가 매수 → 당일 종가
                "ret_close_close" : ret_close_close,   # 전일 종가 → 다음날 종가
                "is_surge"        : is_surge,
            })

        all_records.extend(day_records)

        # 날짜별 간단 결과 출력
        day_df    = pd.DataFrame(day_records)
        cand      = day_df[day_df["score"] >= MIN_SCORE]
        if len(cand) > 0:
            hit_rate  = cand["is_surge"].mean() * 100
            avg_ret   = cand["ret_close_close"].mean()
            print(f"{signal_str} → {next_str} | 후보: {len(cand)}개 | 급등 적중률: {hit_rate:.1f}% | 평균 수익률: {avg_ret:.2f}%")

    # ── 전체 결과 저장 ─────────────────────────
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # ── 종합 통계 ──────────────────────────────
    print("\n" + "=" * 55)
    print("              종합 백테스트 결과")
    print("=" * 55)

    for score_thresh in [3, 4, 5]:
        subset = df_all[df_all["score"] >= score_thresh]
        if len(subset) == 0:
            continue

        surge_rate  = subset["is_surge"].mean() * 100
        avg_ret_cc  = subset["ret_close_close"].mean()
        avg_ret_oc  = subset["ret_open_close"].mean()
        pos_rate    = (subset["ret_close_close"] > 0).mean() * 100

        print(f"\n[ 점수 {score_thresh}점 이상 ] 총 {len(subset)}건")
        print(f"  급등 적중률 (다음날 +10%↑)  : {surge_rate:.1f}%")
        print(f"  양봉 비율 (다음날 +0%↑)      : {pos_rate:.1f}%")
        print(f"  평균 수익률 (종가→종가)       : {avg_ret_cc:.2f}%")
        print(f"  평균 수익률 (시초가→종가)     : {avg_ret_oc:.2f}%")

    # 5점 만점 종목 따로
    perfect = df_all[df_all["score"] == 5]
    if len(perfect) > 0:
        print(f"\n[ 5점 만점 종목 급등 상세 ]")
        surged = perfect[perfect["is_surge"] == True][
            ["signal_date", "target_date", "ticker", "name",
             "vol_ratio", "ret_close_close"]
        ].sort_values("ret_close_close", ascending=False)
        print(surged.head(20).to_string(index=False))

    print("\n" + "=" * 55)
    print(f"전체 결과 저장: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
