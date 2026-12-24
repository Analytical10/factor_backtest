"""按复权、原始行情分别全量核对，只有共同键才进入字段比较。"""
import sys
import numpy as np
import pandas as pd
from .audit_sources import BASIC, STAGE, OUT, BUCKETS, FIELDS, NUM, read_part, csv


def compare(kind):
    inv = {}
    for axis in ['date','id']:
        info = pd.read_csv(OUT / f'{kind}_{axis}_files.csv')
        src = BASIC / f'stock_{kind}_price' / ('data_by_' + axis)
        current = {f.name:f.stat() for f in src.glob('*.pickle')}
        assert len(current)==len(info) and not info[['duplicates','key_mismatch']].any().any()
        assert all(current[r.file].st_size==r.bytes and current[r.file].st_mtime_ns==r.mtime_ns
                   for r in info.itertuples())
        inv[axis] = info
    cal=pd.DatetimeIndex(inv['date'].start).sort_values()
    assert cal.is_unique
    daily, stocks, coverage, jumps = [], [], [], []
    for b in range(BUCKETS):
        x,y=(read_part(kind,axis,b) for axis in ['date','id'])
        assert x.index.is_unique and y.index.is_unique
        to_y=y.index.get_indexer(x.index)
        found=to_y>=0
        used=np.zeros(len(y),bool)
        used[to_y[found]]=True
        only_y=y.index[~used].to_frame(index=False)
        only_x=x.index[~found].to_frame(index=False)
        only_y['side']=np.select([only_y.date<cal.min(),only_y.date>cal.max(),
                                  ~only_y.date.isin(cal)],['earlier','later','off_calendar'],default='id_only')
        only_x['side']='date_only'
        gaps=pd.concat([only_y,only_x],ignore_index=True)
        gaps.to_parquet(OUT/f'{kind}_coverage'/f'{b:02d}.parquet',index=False)
        coverage.append(gaps.groupby(['code','side']).date.agg(['min','max','size']).reset_index())
        left=x.loc[found]
        right=y.iloc[to_y[found]]
        assert left.index.equals(right.index)
        idx=left.index
        flags={}
        for col in FIELDS:
            v,w=left[col],right[col]
            if col in NUM:
                v,w=v.to_numpy(),w.to_numpy()
                flags[col]=(v!=w)&~(np.isnan(v)&np.isnan(w))
            else:
                flags[col]=~(v.eq(w).fillna(False) | (v.isna()&w.isna())).to_numpy(bool)
        flags=pd.DataFrame(flags,index=idx)
        flags['any_diff']=flags.any(axis=1)
        flags['common']=True
        flags['factor_invalid_date']=~(np.isfinite(left.ADJFACTOR)&left.ADJFACTOR.gt(0))
        flags['factor_invalid_id']=~(np.isfinite(right.ADJFACTOR)&right.ADJFACTOR.gt(0))
        flags['nonfinite_date']=~np.isfinite(left[NUM].to_numpy()).all(axis=1)
        flags['nonfinite_id']=~np.isfinite(right[NUM].to_numpy()).all(axis=1)
        ratio=left.ADJFACTOR/right.ADJFACTOR
        prior=ratio.groupby(level='code').shift()
        change=ratio/prior-1
        prior_day=idx.get_level_values('date').to_series(index=idx).groupby(level='code').shift()
        adjacent=cal.get_indexer(idx.get_level_values('date'))-cal.get_indexer(prior_day)==1
        shift=(change.abs()>1e-4)&adjacent&np.isfinite(change)
        flags['factor_jump']=shift
        rec=pd.DataFrame({'prior':prior_day[shift],'ratio_before':prior[shift],'ratio_after':ratio[shift],
                          'relative_change':change[shift]})
        for label,frame in [('date',left),('id',right)]:
            rec[label+'_factor']=frame.ADJFACTOR[shift]
            for c in ['OPEN','CLOSE']:
                ret=frame[c]/frame[c].groupby(level='code').shift()-1
                rec[label+'_'+c+'_return']=ret[shift]
        jumps.append(rec.reset_index())
        mask=flags.any_diff
        diffs=left.loc[mask].add_suffix('_date').join(right.loc[mask].add_suffix('_id'))
        diffs['ratio']=ratio[mask]
        diffs['mask']=flags.loc[mask,FIELDS].to_numpy(dtype='uint16') @ (1<<np.arange(len(FIELDS)))
        diffs.reset_index().to_parquet(OUT/f'{kind}_differences'/f'{b:02d}.parquet',index=False)
        daily.append(flags.groupby(level='date').sum())
        stocks.append(flags.groupby(level='code').sum())
        print(kind,b,len(left),len(diffs),int(flags.ADJFACTOR.sum()),int(shift.sum()),flush=True)
    per_day=pd.concat(daily).groupby(level=0).sum().reindex(cal,fill_value=0)
    per_stock=pd.concat(stocks).sort_index()
    missing=pd.concat(coverage,ignore_index=True).sort_values(['side','code'])
    total=per_day.sum()
    assert total.equals(per_stock.sum())
    assert total['common']+missing.loc[missing.side=='date_only','size'].sum()==inv['date'].rows.sum()
    assert total['common']+missing.loc[missing.side!='date_only','size'].sum()==inv['id'].rows.sum()
    csv(per_day.reset_index().rename(columns={'start':'date'}),kind+'_per_day')
    csv(per_stock.reset_index(),kind+'_per_stock')
    csv(missing,kind+'_coverage_by_stock')
    csv(pd.concat(jumps,ignore_index=True).sort_values(['date','code']),kind+'_jumps')
    print(kind,'counts',total.to_dict(),'codes',per_stock.gt(0).sum().to_dict(),
          'days',per_day.gt(0).sum().to_dict(),missing.groupby('side')['size'].sum().to_dict())


if __name__=='__main__':
    for kind in sys.argv[1:] or ['adj','eod']:
        for suffix in ['differences','coverage']:
            (OUT/f'{kind}_{suffix}').mkdir(parents=True,exist_ok=True)
        compare(kind)
