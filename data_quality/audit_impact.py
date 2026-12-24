"""回测情景仅在内存中切换，绝不写行情目录。"""
import numpy as np
import pandas as pd
from .audit_sources import STAGE,OUT,RESULTS,csv
from evaluation import evaluate
from run import close_return


def load(source):
    return [pd.read_parquet(STAGE/f'{source}_{k}.parquet') for k in ['eligible','prices','close']]


def compare():
    e,p,c=load('date')
    ei,pi,ci=load('id')
    m=pd.read_parquet(STAGE/'minute.parquet')
    add=ei&~e
    print('ID added',add.sum().loc[lambda s:s>0].to_dict(),'removed',(~ei&e).sum().sum())
    i,j=np.where(e!=ei)
    delta=pd.DataFrame({'date':e.index[i],'code':e.columns[j],'in_id':ei.to_numpy()[i,j],
                        'minute_available':m.notna().to_numpy()[i,j]})
    csv(delta,'pool_changes')
    print(delta.groupby('code').agg({'minute_available':'sum','date':['min','max','size']}))
    print('missing eligibility', e.sum().sum(),ei.sum().sum())
    assert not (e&~ei).any().any()
    old=RESULTS/'20190102_20260312'
    records,details,paired=[],[],[]
    for method in ['daily','minute']:
        ref=None
        for scenario,codes in [('base',[]),('000001',['000001.SZ']),('000998',['000998.SZ']),
                ('000078',['000078.SZ']),('continuous',['000001.SZ','000078.SZ']),
                ('common',list(e.columns)),('id',list(e.columns))]:
            if scenario=='id':
                usable,prices,close=ei,pi,ci
            elif scenario=='common':
                usable=e
                prices=pi.where(p.notna()).fillna(p)
                close=ci.where(c.notna()).fillna(c)
            else:
                usable,prices,close=e,p.copy(),c.copy()
                for mat,other in [(prices,pi),(close,ci)]:
                    if codes:
                        mat[codes]=other[codes].where(mat[codes].notna()).fillna(mat[codes])
            score=close_return({'close':close}).loc[e.index] if method=='daily' else m
            r=evaluate(score,usable,prices)
            if ref is None:
                ref=r
            if scenario in ('base','000001'):
                prefix=('adjusted_' if scenario=='000001' else '')+method
                for k,t in [('rank_ic',r.ic),('excess',r.excess)]:
                    orig=pd.read_csv(old/f'{prefix}_{k}.csv',index_col=0,parse_dates=[0])
                    orig.columns=t.columns
                    pd.testing.assert_frame_equal(t,orig,check_names=False,check_index_type=False,atol=1e-12,rtol=1e-12)
            diff=r.ic-ref.ic
            exdiff=r.excess-ref.excess
            spread=r.excess.Q10-r.excess.Q1
            changed=(r.groups.fillna(0)!=ref.groups.fillna(0))
            row={'factor':method,'scenario':scenario,'eligible':usable.sum().sum(),
                 'group_days':int(changed.any(axis=1).sum()),'group_cells':int(changed.sum().sum()),
                 'Q1':r.excess.Q1.sum(),'Q10':r.excess.Q10.sum(),'spread':spread.sum(),
                 'spread_delta':spread.sum()-(ref.excess.Q10-ref.excess.Q1).sum(),
                 'group_max_delta':exdiff.abs().max().max(),'group_max_date':exdiff.abs().max(axis=1).idxmax()}
            day=pd.DataFrame({'factor':method,'scenario':scenario,'signal':e.index,'sell':r.excess.index,
                              'group_cells':changed.sum(axis=1).values,
                              'max_abs_excess_delta':exdiff.abs().max(axis=1).values,
                              'spread_delta':(exdiff.Q10-exdiff.Q1).values})
            for n in (1,5,20):
                row.update({f'IC{n}':r.ic[n].mean(),f'delta_IC{n}':diff[n].mean(),
                            f'max_abs_delta_IC{n}':diff[n].abs().max(),f'days_IC{n}':diff[n].abs().gt(1e-10).sum(),
                            f'pairs{n}':r.audit[f'配对{n}日'].sum()})
                day[f'delta_IC{n}']=diff[n].values
                if method=='daily' and scenario=='common':
                    delta_ret=(r.returns[n]-ref.returns[n]).where(e)
                    ri,rj=np.where(delta_ret.abs()>1e-4)
                    paired.append(pd.DataFrame({'horizon':n,'signal':e.index[ri],'code':e.columns[rj],
                                     'date_return':ref.returns[n].to_numpy()[ri,rj],
                                     'id_return':r.returns[n].to_numpy()[ri,rj]}))
            print(method,scenario,row['IC1'],row['spread'],row['group_cells'],flush=True)
            records.append(row)
            details.append(day)
    csv(pd.DataFrame(records),'impact')
    csv(pd.concat(details),'impact_days')
    csv(pd.concat(paired),'affected_returns')


if __name__=='__main__':
    compare()
