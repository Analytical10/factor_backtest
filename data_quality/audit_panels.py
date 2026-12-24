"""在原回测的信号日、股票池和筛选规则下，从两种存储重新建表。"""
import pandas as pd
from .audit_sources import BASIC, STAGE, BUCKETS
from market import calendar, table, FLAGS, membership, screen
from minute import load_minutes
from run import minute_dispersion


def build():
    days,signals=calendar(BASIC,'2019-01-02','2026-03-12',1)
    hs,zz=(table(BASIC,name+'成分总表',signals,True).loc[signals] for name in ['hs300','zz500'])
    codes=pd.Index(sorted(set(hs.stack().dropna()) | set(zz.stack().dropna())))
    members,_=membership(hs,zz,pd.DataFrame(True,index=signals,columns=codes))
    print('成分股票',len(codes))
    tags={}
    for key,name in FLAGS.items():
        f=table(BASIC,name,signals)
        assert codes.difference(f.columns).empty, name
        tags[key]=f.reindex(index=signals,columns=codes)
        if key=='halt':
            halt=f.reindex(index=days,columns=codes).eq(1)
        del f
    for source in ['date','id']:
        chosen=[]
        for b in range(BUCKETS):
            part=pd.read_parquet(STAGE/f'adj_{source}'/f'{b:02d}',
                          columns=['code','date','OPEN','CLOSE','VOLUME','TRADESTATUS','is_ST'])
            chosen.append(part[part.code.isin(codes)&part.date.isin(days)])
        t=pd.concat(chosen,ignore_index=True).set_index(['date','code'])
        def wide(s):
            return s.unstack().reindex(index=days,columns=codes)
        present=wide(pd.Series(True,index=t.index)).eq(True)
        is_halt=wide(t.TRADESTATUS.str.contains('停牌')).eq(True)
        op=wide(t.OPEN)
        v=wide(t.VOLUME)
        close=wide(t.CLOSE)
        quotes={'st':wide(t.is_ST).eq(True),'halt':is_halt,'close':close,'volume':v}
        now=members&present.loc[signals]
        # 每个来源仅对匹配到当日成分的单元格使用标签。
        e,_=screen(now,{k:v.loc[signals] for k,v in quotes.items()},tags)
        tradable=op.where(~halt&~is_halt&v.gt(0)&op.gt(0))
        print(source,'匹配',now.sum().sum(),'入池',e.sum().sum(),flush=True)
        for k,frame in [('eligible',e),('prices',tradable),('close',close.where(close>0).loc[:signals[-1]])]:
            previous=STAGE.parent/'long_20190102_20260312'/f'{k}.parquet'
            if source=='date' and previous.exists():
                ref=pd.read_parquet(previous)
                ref=ref.reindex(columns=codes,fill_value=False if k=='eligible' else float('nan'))
                pd.testing.assert_frame_equal(frame,ref,check_names=False,check_dtype=False,check_exact=True)
            frame.to_parquet(STAGE/f'{source}_{k}.parquet')
    stats,_=load_minutes(signals,codes)
    minute_dispersion(stats).to_parquet(STAGE/'minute.parquet')


if __name__=='__main__':
    build()
