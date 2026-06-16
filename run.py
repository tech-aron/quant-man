"""
통합 실행 스크립트
- 후보 추출: python run.py candidate --date 20260430
- 검증:      python run.py validate  --date 20260430
  (--date = 신호일, 다음 거래일 실제 등락률과 대조)

설치: pip install finance-datareader tqdm pandas
"""

import argparse
import time
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, timedelta
from tqdm import tqdm

# ────────────────────────────────────────────
# 공통 설정
# ────────────────────────────────────────────
DATA_LOOKBACK_DAYS = 120   # 지표 계산용 과거 데이터 (일)
SLEEP_SEC          = 0.15
SURGE_THRESHOLD    = 10.0

# 역산 기반 점수 조건 v2 (3기간 검증 반영)
# 제거: 거래량2배↑ (리프트 -11.9%), 20일고점돌파 (리프트 +0.7%)
# 추가: 전날+30%↑ 3점, 52주위치70%↑ 1점
def calc_score(row: dict) -> int:
    if row["amount_억"] < 10:
        return 0
    s = 0
    if row["prev_pct"] >= 30:   s += 3   # 상한가급 ★★★
    elif row["prev_pct"] >= 10: s += 2   # 강한 급등
    elif row["prev_pct"] >= 5:  s += 1   # 중간 상승
    if row["amount_억"] >= 50:  s += 1   # 거래대금
    if row["pos_52w"] and row["pos_52w"] >= 70: s += 1  # 52주 고점 근처
    return s


# ────────────────────────────────────────────
# 공통 함수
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


def get_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame | None:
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
    high_20d   = df.iloc[max(0, base_idx - 20):base_idx]["고가"].max()
    broke_high = row["고가"] >= high_20d

    w52 = df.iloc[max(0, base_idx - 252):base_idx]["종가"]
    h52, l52 = w52.max(), w52.min()
    pos_52w  = round((row["종가"] - l52) / (h52 - l52) * 100, 1) if h52 > l52 else None

    return {
        "prev_close"      : row["종가"],
        "prev_pct"        : round(row["등락률"], 2),
        "prev_volume"     : int(row["거래량"]),
        "vol_ratio"       : round(vol_ratio, 2),
        "amount_억"       : round(amount_억, 1),
        "broke_20d_high"  : broke_high,
        "pos_52w"         : pos_52w,
        "vol_ratio_2d"    : round(row["거래량"] / row2["거래량"], 2) if row2["거래량"] > 0 else None,
    }


# ────────────────────────────────────────────
# 모드 1: 후보 추출 (candidate)
# ────────────────────────────────────────────
def run_candidate(signal_date: str):
    """
    signal_date 기준 데이터로 다음날 매매 후보 추출
    예: signal_date = "20260430" → 4/30 데이터로 5/4 후보
    """
    dt    = datetime.strptime(signal_date, "%Y%m%d")
    start = (dt - timedelta(days=DATA_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end   = dt.strftime("%Y-%m-%d")

    print(f"\n[후보 추출 모드]")
    print(f"신호일: {end} 기준 → 다음 거래일 매매 후보\n")

    tickers = get_all_tickers()
    results = []

    for t in tqdm(tickers, desc="스캔 중"):
        df = get_ohlcv(t["ticker"], start, end)
        if df is None:
            time.sleep(SLEEP_SEC)
            continue

        # 신호일이 데이터에 있는지 확인
        target_dt = pd.to_datetime(end)
        if target_dt not in df.index:
            # 없으면 마지막 거래일 사용
            base_idx = len(df) - 1
        else:
            base_idx = df.index.get_loc(target_dt)

        feat = calc_features(df, base_idx)
        if feat is None:
            time.sleep(SLEEP_SEC)
            continue

        score = calc_score(feat)
        results.append({
            "ticker": t["ticker"], "name": t["name"], "market": t["market"],
            "score": score, **feat
        })
        time.sleep(SLEEP_SEC)

    df_result = pd.DataFrame(results)
    candidates = df_result[df_result["score"] >= 3].sort_values(
        ["score", "prev_pct", "amount_억"], ascending=False
    ).reset_index(drop=True)
    candidates.index += 1

    out_file = f"candidates_{signal_date}.csv"
    candidates.to_csv(out_file, index=False, encoding="utf-8-sig")

    print(f"\n완료! 전체: {len(df_result)}개 / 후보(3점↑): {len(candidates)}개")
    print(f"저장: {out_file}\n")

    cols = ["ticker", "name", "market", "score", "prev_pct",
            "vol_ratio", "amount_억", "broke_20d_high", "pos_52w"]

    for s in [5, 4, 3]:
        sub = candidates[candidates["score"] == s]
        if len(sub) == 0:
            continue
        print(f"─── {s}점 ({len(sub)}개) ───")
        print(sub[cols].to_string())
        print()


# ────────────────────────────────────────────
# 모드 2: 검증 (validate)
# ────────────────────────────────────────────
def run_validate(signal_date: str):
    """
    signal_date 기준으로 뽑은 후보가 다음날 실제로 어떻게 됐는지 검증
    candidates_{signal_date}.csv 파일이 있어야 함
    """
    cand_file = f"candidates_{signal_date}.csv"
    try:
        cand = pd.read_csv(cand_file, dtype={'ticker': str})
    except FileNotFoundError:
        print(f"[오류] {cand_file} 없음. 먼저 candidate 모드 실행하세요.")
        return

    # 다음 거래일 계산 (KS11으로 실제 거래일 확인)
    dt    = datetime.strptime(signal_date, "%Y%m%d")
    start = dt.strftime("%Y-%m-%d")
    end   = (dt + timedelta(days=10)).strftime("%Y-%m-%d")  # 여유있게 10일 후까지
    idx_df = fdr.DataReader("KS11", start, end)
    trading_days = pd.to_datetime(idx_df.index).tolist()

    if len(trading_days) < 2:
        print("다음 거래일 데이터 없음. 날짜 확인 필요.")
        return

    next_day = trading_days[1].strftime("%Y-%m-%d")
    print(f"\n[검증 모드]")
    print(f"신호일: {signal_date} → 검증일: {next_day}\n")

    results = []
    for _, row in tqdm(cand.iterrows(), total=len(cand), desc="실제 등락 수집"):
        try:
            df = fdr.DataReader(row["ticker"], next_day, next_day)
            if df is None or df.empty:
                continue
            df = df.rename(columns={"Close": "종가", "Change": "등락률", "Open": "시가"})
            if "등락률" not in df.columns:
                continue
            pct = df["등락률"].iloc[-1]
            if abs(pct) < 2:
                pct *= 100
            open_p  = df["시가"].iloc[-1] if "시가" in df.columns else None
            close_p = df["종가"].iloc[-1]
            ret_oc  = round((close_p - open_p) / open_p * 100, 2) if open_p else None

            results.append({
                "ticker"    : row["ticker"],
                "name"      : row["name"],
                "actual_pct": round(pct, 2),
                "ret_oc"    : ret_oc,
            })
            time.sleep(0.1)
        except Exception as e:
            # print(f"오류 ({row['ticker']}): {e}")
            continue

    df_actual = pd.DataFrame(results)
    if df_actual.empty:
        print(f"\n[오류] {next_day}의 데이터를 가져오지 못했습니다. (종목 코드 형식 문제 또는 데이터 미발표)")
        return

    merged = cand.merge(df_actual, on=["ticker", "name"])
    merged["is_surge"] = merged["actual_pct"] >= SURGE_THRESHOLD

    out_file = f"validation_{signal_date}.csv"
    merged.to_csv(out_file, index=False, encoding="utf-8-sig")

    # 결과 출력
    print(f"\n검증일({next_day}) 결과")
    print("=" * 55)
    for s in [5, 4, 3]:
        sub = merged[merged["score"] == s]
        if len(sub) == 0:
            continue
        surge    = sub["is_surge"].sum()
        avg_ret  = sub["actual_pct"].mean()
        pos_rate = (sub["actual_pct"] > 0).mean() * 100
        print(f"{s}점: {len(sub)}개 | 급등 {surge}개({surge/len(sub)*100:.1f}%) | 평균수익 {avg_ret:.2f}% | 양봉 {pos_rate:.1f}%")

    print()
    print(f"── 실제 급등 종목 ──")
    surged = merged[merged["is_surge"]].sort_values("actual_pct", ascending=False)
    cols = ["name", "market", "score", "prev_pct", "vol_ratio", "amount_억", "actual_pct"]
    if len(surged) > 0:
        print(surged[cols].to_string(index=False))
    else:
        print("없음")

    print()
    print(f"── 5점 종목 상세 ──")
    five = merged[merged["score"] == 5].sort_values("actual_pct", ascending=False)
    print(five[cols].to_string(index=False))
    print(f"\n저장: {out_file}")


# ────────────────────────────────────────────
# 실행
# ────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="급등주 후보 추출 / 검증")
    parser.add_argument("mode", choices=["candidate", "validate"],
                        help="candidate: 후보 추출 / validate: 결과 검증")
    parser.add_argument("--date", required=True,
                        help="신호일 (YYYYMMDD), 예: 20260430")
    args = parser.parse_args()

    if args.mode == "candidate":
        run_candidate(args.date)
    else:
        run_validate(args.date)