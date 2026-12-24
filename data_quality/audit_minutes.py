"""仅在两来源系数显著不同的日期交叉核查分钟文件中的 adj_factor。"""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from .audit_sources import OUT, csv
from config import MINUTES


def inspect(job):
    path, codes = job
    bars=pq.read_table(path, columns=['symbol','adj_factor'],
                       filters=[('symbol','in',codes)],use_threads=False).to_pandas()
    rows=[]
    for code,v in bars.groupby('symbol').adj_factor:
        rows.append([pd.Timestamp(path.stem),code,len(v),v.count(),v.min(),v.max()])
    return rows


def check():
    f=pd.read_csv(OUT/'factor_dates.csv',parse_dates=['日期'])
    f=f[(f.比值-1).abs()>1e-4].copy()
    paths={pd.Timestamp(p.stem):p for p in MINUTES.glob('????????.parquet')}
    jobs=[(paths[d],t.代码.unique().tolist()) for d,t in f.groupby('日期') if d in paths]
    rows=[]
    with ThreadPoolExecutor(4) as workers:
        for i,rec in enumerate(workers.map(inspect,jobs),1):
            rows.extend(rec)
            if i%400==0: print(i,'/',len(jobs),flush=True)
    m=pd.DataFrame(rows,columns=['日期','代码','记录数','非空数','分钟最小','分钟最大'])
    t=f[f.日期.isin(paths)].merge(m,how='left',on=['日期','代码'],validate='many_to_one')
    classify(t)


def classify(t):
    valid=(t.记录数==241)&(t.非空数==241)&(t.分钟最小==t.分钟最大)
    # 源系数保留六位小数，按百万分之一为单位，避免浮点边界误判。
    def matches(other):
        return ((t.分钟最小*1e6).round()-(other*1e6).round()).abs()<=1
    t['核对结果']=np.select([~valid,matches(t.按日系数),matches(t.按代码系数)],
                              ['无完整分钟系数','吻合按日','吻合按代码'],default='两边均不吻合')
    csv(t,'minute_check')
    s=t.groupby(['行情','代码','核对结果']).日期.agg(['min','max','size']).reset_index()
    csv(s,'minute_summary')
    print(s.to_string(index=False))


if __name__=='__main__':
    check()
