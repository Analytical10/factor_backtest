"""生成按股票、交易日和连续差异区间的中文索引。"""
import numpy as np
import pandas as pd
from .audit_sources import BASIC,OUT,STAGE,FIELDS,csv


def collect():
    summaries,periods,observations,others,counts=[],[],[],[],[]
    eligible=pd.read_parquet(STAGE/'date_eligible.parquet')
    for key,label in [('adj','复权'),('eod','未复权')]:
        table=pd.read_parquet(OUT/f'{key}_differences').sort_values(['code','date'])
        cal=pd.DatetimeIndex(pd.read_csv(OUT/f'{key}_date_files.csv').start)
        for f,col in enumerate(FIELDS):
            sub=table[(table['mask'] & (1<<f))>0]
            counts.append([label,col,len(sub),sub.code.nunique(),sub.date.nunique()])
            if col not in ['OPEN','HIGH','LOW','CLOSE','ADJFACTOR']:
                if col=='PRECLOSE':
                    sub=sub[(sub['mask'] & 256)==0]
                others.append(pd.DataFrame({'行情':label,'代码':sub.code,'日期':sub.date,'字段':col,
                            '按日值':sub[col+'_date'],'按代码值':sub[col+'_id']}))
        d=table.loc[table.ADJFACTOR_date!=table.ADJFACTOR_id].copy()
        d['abs_delta']=(d.ADJFACTOR_date-d.ADJFACTOR_id).abs()
        d['rel_delta']=d.ratio.sub(1).abs()
        d['in_pool']=False
        for code,g in d.groupby('code'):
            pool=eligible[code].reindex(g.date,fill_value=False) if code in eligible else pd.Series(False,index=g.date)
            d.loc[g.index,'in_pool']=pool.to_numpy()
            spans=np.cumsum(np.r_[True,np.diff(cal.get_indexer(g.date))!=1])
            summaries.append([label,code,g.date.min(),g.date.max(),len(g),spans.max(),pool.sum(),
                              g.abs_delta.max(),g.rel_delta.max(),g.ratio.min(),g.ratio.max()])
            for _,v in g.groupby(spans):
                periods.append([label,code,v.date.min(),v.date.max(),len(v),v.ratio.min(),v.ratio.max()])
        obs=d[['code','date','ADJFACTOR_date','ADJFACTOR_id','ratio','OPEN_date','OPEN_id',
               'CLOSE_date','CLOSE_id','in_pool']].copy()
        obs.columns='代码 日期 按日系数 按代码系数 比值 按日开盘 按代码开盘 按日收盘 按代码收盘 原回测入池'.split()
        obs.insert(0,'行情',label)
        observations.append(obs)
    csv(pd.DataFrame(summaries,columns='行情 代码 首次差异 最后差异 差异日数 连续段数 原回测入池日数 最大绝对差 最大相对差 最小比值 最大比值'.split()),'factor_stocks')
    csv(pd.DataFrame(periods,columns='行情 代码 开始 结束 交易日数 最小比值 最大比值'.split()),'factor_ranges')
    csv(pd.concat(observations),'factor_dates')
    csv(pd.concat(others),'other_fields')
    csv(pd.DataFrame(counts,columns='行情 字段 差异股票日 股票数 日期数'.split()),'fields')


if __name__=='__main__':
    collect()
