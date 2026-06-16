import pandas as pd
import FinanceDataReader as fdr
import time
from tqdm import tqdm
from datetime import datetime, timedelta

# 역산 결과 기반으로 조건 재설계
# 핵심: 거래대금 >> 거래량 >> 20일고점 (종가/고가는 버림)

tickers_kospi  = fdr.StockListing("KOSPI")[["Code","Name"]]
tickers_kosdaq = fdr.StockListing("KOSDAQ")[["Code","Name"]]
tickers_kospi["market"]  = "KOSPI"
tickers_kosdaq["market"] = "KOSDAQ"
tickers = pd.concat([tickers_kospi, tickers_kosdaq])
tickers.columns = ["ticker","name","market"]

results = []
start = "2025-12-01"
end   = "2026-04-27"  # 어제까지

for _, row in tqdm(tickers.iterrows(), total=len(tickers)):
    try:
        df = fdr.DataReader(row["ticker"], start, end)
        if df is None or len(df) < 10: continue
        df = df.rename(columns={"Open":"시가","High":"고가","Low":"저가","Close":"종가","Volume":"거래량","Change":"등락률"})
        if "등락률" not in df.columns: df["등락률"] = df["종가"].pct_change()*100
        if df["등락률"].abs().max() < 2: df["등락률"] *= 100
        df["거래대금_억"] = df["종가"] * df["거래량"] / 1e8

        base = df.iloc[-1]  # 4/27 데이터
        vol_20 = df["거래량"].iloc[-21:-1].mean()
        vol_ratio = base["거래량"] / vol_20 if vol_20 > 0 else 0
        amount = base["거래대금_억"]
        broke_high = base["고가"] >= df["고가"].iloc[-21:-1].max()

        # 역산 기반 새 점수 (거래대금 2점, 거래량 1점, 고점돌파 1점)
        score = 0
        if amount >= 50:   score += 2   # 거래대금 50억 이상 (리프트 가장 높음)
        elif amount >= 10: score += 1
        if vol_ratio >= 2: score += 1   # 거래량 2배 이상
        if broke_high:     score += 1   # 20일 고점 돌파

        results.append({
            "ticker": row["ticker"], "name": row["name"], "market": row["market"],
            "score": score, "vol_ratio": round(vol_ratio,2),
            "amount_억": round(amount,1), "broke_20d_high": broke_high,
            "prev_pct": round(base["등락률"],2)
        })
        time.sleep(0.15)
    except: continue

df_r = pd.DataFrame(results)
top  = df_r[df_r["score"] >= 3].sort_values(["score","vol_ratio"], ascending=False)
print(top.head(30).to_string(index=False))
top.to_csv("candidates_0428.csv", index=False, encoding="utf-8-sig")

# if __name__ == "__main__":
#     main()
