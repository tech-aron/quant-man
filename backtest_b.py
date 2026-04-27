"""
역산 검증: 급등한 종목의 전날 지표가 어땠는가?
- 4월 실제 급등 종목을 전부 찾고
- 그 전날 5가지 지표가 각각 몇 % 해당됐는지 분석
- 지표별 변별력 측정
- 급등 종목 vs 비급등 종목 지표 분포 비교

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
BACKTEST_START  = "2026-04-01"
BACKTEST_END    = "2026-04-25"
DATA_START      = "2025-12-01"
SURGE_THRESHOLD = 10.0
SLEEP_SEC       = 0.15

MIN_VOL_RATIO        = 1.5
MIN_AMOUNT           = 5
MIN_CLOSE_HIGH_RATIO = 0.90
MIN_CONSEC_VOL_DAYS  = 2

OUTPUT_FILE = "reverse_analysis.csv"

# ────────────────────────────────────────────
# 공통 함수 (backtest와 동일)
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


def calc_features(df: pd.DataFrame, base_idx: int) -> dict | None:
    if base_idx < 5:
        return None
    row  = df.iloc[base_idx]
    row2 = df.iloc[base_idx - 1]

    vol_window = df.iloc[max(0, base_idx - 20):base_idx]["거래량"]
    avg_vol_20 = vol_window.mean()
    vol_ratio  = row["거래량"] / avg_vol_20 if avg_vol_20 > 0 else 0
    amount_억  = row["거래대금_억"]
    close_high_ratio = row["종가"] / row["고가"] if row["고가"] > 0 else 0

    consec = 0
    for i in range(base_idx, max(0, base_idx - 10), -1):
        if i == 0: break
        if df.iloc[i]["거래량"] > df.iloc[i - 1]["거래량"]: consec += 1
        else: break

    high_20d   = df.iloc[max(0, base_idx - 20):base_idx]["고가"].max()
    broke_high = row["고가"] >= high_20d

    w52  = df.iloc[max(0, base_idx - 252):base_idx]["종가"]
    h52, l52 = w52.max(), w52.min()
    pos_52w  = round((row["종가"] - l52) / (h52 - l52) * 100, 1) if h52 > l52 else None

    score = sum([
        vol_ratio        >= MIN_VOL_RATIO,
        amount_억        >= MIN_AMOUNT,
        close_high_ratio >= MIN_CLOSE_HIGH_RATIO,
        consec           >= MIN_CONSEC_VOL_DAYS,
        broke_high,
    ])

    return {
        "prev_close"          : row["종가"],
        "prev_pct"            : round(row["등락률"], 2),
        "vol_ratio"           : round(vol_ratio, 2),
        "amount_억"           : round(amount_억, 1),
        "close_high_ratio"    : round(close_high_ratio, 3),
        "consec_vol_days"     : consec,
        "broke_20d_high"      : broke_high,
        "pos_52w"             : pos_52w,
        # 조건별 개별 충족 여부
        "cond_vol"            : vol_ratio >= MIN_VOL_RATIO,
        "cond_amount"         : amount_억 >= MIN_AMOUNT,
        "cond_close_high"     : close_high_ratio >= MIN_CLOSE_HIGH_RATIO,
        "cond_consec"         : consec >= MIN_CONSEC_VOL_DAYS,
        "cond_broke_high"     : broke_high,
        "score"               : score,
    }


# ────────────────────────────────────────────
# 메인
# ────────────────────────────────────────────
def main():
    print(f"역산 분석 기간: {BACKTEST_START} ~ {BACKTEST_END}\n")

    tickers = get_all_tickers()

    idx_df       = fdr.DataReader("KS11", BACKTEST_START, BACKTEST_END)
    trading_days = pd.to_datetime(idx_df.index).tolist()

    # 데이터 로딩
    print("전체 종목 데이터 로딩 중...")
    stock_data = {}
    for t in tqdm(tickers, desc="데이터 로딩"):
        df = get_ohlcv(t["ticker"])
        if df is not None:
            stock_data[t["ticker"]] = {"df": df, "name": t["name"], "market": t["market"]}
        time.sleep(SLEEP_SEC)
    print(f"로딩 완료: {len(stock_data)}개\n")

    all_records = []

    for i, signal_day in enumerate(trading_days):
        if i + 1 >= len(trading_days):
            continue
        next_day = trading_days[i + 1]

        for ticker, info in stock_data.items():
            df = info["df"]
            if signal_day not in df.index or next_day not in df.index:
                continue

            base_idx = df.index.get_loc(signal_day)
            next_idx = df.index.get_loc(next_day)

            feat = calc_features(df, base_idx)
            if feat is None:
                continue

            next_row   = df.iloc[next_idx]
            surge_pct  = round(next_row["등락률"], 2)
            is_surge   = surge_pct >= SURGE_THRESHOLD

            all_records.append({
                "signal_date" : signal_day.strftime("%Y-%m-%d"),
                "target_date" : next_day.strftime("%Y-%m-%d"),
                "ticker"      : ticker,
                "name"        : info["name"],
                "market"      : info["market"],
                "surge_pct"   : surge_pct,
                "is_surge"    : is_surge,
                **feat,
            })

    df_all = pd.DataFrame(all_records)
    df_all.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    surge     = df_all[df_all["is_surge"] == True]
    non_surge = df_all[df_all["is_surge"] == False]

    total_surge = len(surge)

    print("=" * 60)
    print(f"  4월 전체 급등 이벤트: {total_surge}건 / 전체 {len(df_all)}건")
    print(f"  전체 급등 비율: {total_surge/len(df_all)*100:.2f}%")
    print("=" * 60)

    # ── 핵심: 조건별 변별력 분석 ──────────────────
    print("\n[ 조건별 변별력 분석 ]")
    print(f"{'조건':<20} {'급등종목 충족률':>15} {'비급등 충족률':>15} {'차이(리프트)':>12}")
    print("-" * 65)

    cond_cols = {
        "거래량 1.5배↑"    : "cond_vol",
        "거래대금 5억↑"    : "cond_amount",
        "종가/고가 0.9↑"   : "cond_close_high",
        "연속거래량 2일↑"  : "cond_consec",
        "20일 고점 돌파"   : "cond_broke_high",
    }

    for label, col in cond_cols.items():
        surge_rate     = surge[col].mean() * 100
        non_surge_rate = non_surge[col].mean() * 100
        lift           = surge_rate - non_surge_rate
        print(f"{label:<20} {surge_rate:>14.1f}% {non_surge_rate:>14.1f}% {lift:>+11.1f}%p")

    # ── 점수별 급등 종목 포함 비율 ─────────────────
    print("\n[ 급등 종목의 점수 분포 ]")
    print("(이 점수 분포가 비급등과 다를수록 지표가 유효)")
    print(f"{'점수':<6} {'급등 종목':>10} {'비급등 종목':>12} {'급등 내 비율':>12} {'급등 확률':>10}")
    print("-" * 55)

    for s in range(6):
        s_surge     = (surge["score"] == s).sum()
        s_non       = (non_surge["score"] == s).sum()
        s_total     = s_surge + s_non
        pct_in_surge = s_surge / total_surge * 100 if total_surge > 0 else 0
        prob_surge   = s_surge / s_total * 100 if s_total > 0 else 0
        print(f"{s}점    {s_surge:>10}건  {s_non:>10}건  {pct_in_surge:>11.1f}%  {prob_surge:>9.1f}%")

    # ── 급등 종목 중 5점 만점 상세 ────────────────
    surge_5 = surge[surge["score"] == 5]
    print(f"\n[ 급등 종목 중 5점 만점: {len(surge_5)}건 / 전체 급등 {total_surge}건 ({len(surge_5)/total_surge*100:.1f}%) ]")

    # ── 지표값 분포 비교 (평균) ─────────────────────
    print("\n[ 급등 vs 비급등 지표 평균값 비교 ]")
    print(f"{'지표':<20} {'급등 평균':>12} {'비급등 평균':>12}")
    print("-" * 46)
    metrics = {
        "거래량 배율"    : "vol_ratio",
        "거래대금(억)"   : "amount_억",
        "종가/고가 비율" : "close_high_ratio",
        "연속 거래량일"  : "consec_vol_days",
        "52주 위치(%)"   : "pos_52w",
        "전날 등락률(%)" : "prev_pct",
    }
    for label, col in metrics.items():
        s_mean  = surge[col].mean()
        ns_mean = non_surge[col].mean()
        print(f"{label:<20} {s_mean:>12.2f} {ns_mean:>12.2f}")

    print("\n" + "=" * 60)
    print("→ '차이(리프트)'가 클수록 그 조건이 급등 예측에 유효")
    print("→ '급등 확률'이 높은 점수 구간이 실제 진입 기준")
    print(f"→ 전체 저장: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()