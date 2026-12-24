"""只读扫描两套行情。按代码分块暂存，核对完整股票日键和全部字段。"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from config import BASIC

ARCHIVE = Path(__file__).resolve().parent
RESULTS = ARCHIVE / 'results'
STAGE = ARCHIVE / '.cache' / 'source_audit'
OUT = RESULTS / 'source_audit'
BUCKETS = 24
PRICE = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'PRECLOSE']
NUM = PRICE + ['VOLUME', 'AMOUNT', 'pct_chg', 'ADJFACTOR']
FIELDS = NUM + ['TRADESTATUS', 'is_ST']
KEY = ['code', 'date']


def csv(df, name):
    df.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')


def scan(kind, axis):
    source = BASIC / f'stock_{kind}_price' / ('data_by_' + axis)
    dest = STAGE / f'{kind}_{axis}'
    dest.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    names = {'S_DQ_' + ('ADJ' if k in PRICE and kind=='adj' else '') + k: k
             for k in FIELDS if k not in ['pct_chg','is_ST']}
    files = sorted(source.glob('*.pickle'))
    inventory, issues, frames = [], [], []
    for i, path in enumerate(files, 1):
        st = path.stat()
        t = pd.read_pickle(path)
        label = 'S_INFO_WINDCODE' if axis=='date' else 'TRADE_DT'
        if t.index.name != label or not t.columns.is_unique:
            raise ValueError(f'{path} 键异常')
        t = t.reset_index().rename(columns={**names,'S_INFO_WINDCODE':'code','TRADE_DT':'date'})
        if set(t.columns) != set(KEY+FIELDS):
            raise ValueError(f'{path} {t.columns}')
        if axis=='date':
            bad = t.date.to_numpy()!=path.stem
            if not bad.any():
                t['date'] = pd.Timestamp(path.stem)
        else:
            bad = t.code.to_numpy()!=path.stem
        if bad.any():
            issues.append(t.loc[bad,KEY].assign(file=path.name))
        t['date'] = pd.DatetimeIndex(t.date).as_unit('us')
        if not t.date.dt.normalize().equals(t.date) or t.date.isna().any():
            raise ValueError(f'{path} 日期格式异常')
        index_key = 'code' if axis=='date' else 'date'
        inventory.append([path.name, len(t), str(t.date.min().date()), str(t.date.max().date()),
                          int(bad.sum()), int(t[index_key].duplicated().sum()),
                          st.st_size,st.st_mtime_ns])
        frames.append(t)
        if i % 180 == 0 or i == len(files):
            df = pd.concat(frames, ignore_index=True)
            frames.clear()
            labels, codes = pd.factorize(df.code,sort=False)
            if (labels<0).any() or not all(re.fullmatch(r'[0-9]{6}\.(SH|SZ|BJ)',c) for c in codes):
                raise ValueError('股票代码异常')
            if not df.is_ST.dropna().isin([True,False]).all():
                raise ValueError('is_ST 存在非布尔值')
            df['is_ST'] = df.is_ST.astype('boolean')
            df['TRADESTATUS'] = df.TRADESTATUS.astype('string')
            buckets = np.array([int(c[:6])%BUCKETS for c in codes])[labels]
            for b, part in df.groupby(buckets,sort=False):
                folder = dest / f'{b:02d}'
                folder.mkdir(exist_ok=True)
                part.to_parquet(folder / f'{i:05d}.parquet', index=False,compression='snappy')
            del df,part
            if i%900==0 or i==len(files):
                print(kind,axis,i,len(files),sum(row[1] for row in inventory),flush=True)
    inv=pd.DataFrame(inventory,columns=['file','rows','start','end','key_mismatch','duplicates','bytes','mtime_ns'])
    csv(inv,f'{kind}_{axis}_files')
    if issues:
        csv(pd.concat(issues), f'{kind}_{axis}_bad_keys')
    print(kind,axis,inv[['rows','key_mismatch','duplicates']].sum().to_dict(),flush=True)


def read_part(kind, axis, b, columns=None):
    frame=pd.read_parquet(STAGE / f'{kind}_{axis}' / f'{b:02d}', columns=columns)
    return frame.set_index(KEY).sort_index()


if __name__=='__main__':
    import sys
    for kind in sys.argv[1:] or ['adj','eod']:
        for axis in ['date','id']:
            scan(kind,axis)
