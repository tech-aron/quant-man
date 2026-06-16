import pandas as pd
import FinanceDataReader as fdr
import time
from tqdm import tqdm

cand = pd.read_csv('candidates_today.csv')

results = []
for _, row in tqdm(cand.iterrows(), total=len(cand)):
    try:
        df = fdr.DataReader(row['ticker'], '2026-04-28', '2026-04-28')
        if df is None or df.empty:
            continue
        df = df.rename(columns={'Close':'종가','Change':'등락률'})
        if '등락률' not in df.columns:
            continue
        pct = df['등락률'].iloc[-1]
        if abs(pct) < 2:
            pct *= 100
        results.append({'ticker': row['ticker'], 'name': row['name'], 'actual_pct': round(pct, 2)})
        time.sleep(0.1)
    except:
        continue

df_actual = pd.DataFrame(results)
merged = cand.merge(df_actual, on=['ticker', 'name'])
merged.to_csv('validation_0428.csv', index=False, encoding='utf-8-sig')
print('저장완료')
print(merged[['name','vol_ratio','amount_억','actual_pct']].sort_values('actual_pct', ascending=False).head(20).to_string())