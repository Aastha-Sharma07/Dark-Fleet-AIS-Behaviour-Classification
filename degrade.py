import numpy as np, pandas as pd
def degrade_keep(codes, ts, params, seed):
    """Gilbert-Elliott dropout. returns boolean keep mask (ship-wise sorted arrays)."""
    pgb, pbg, dg, db, extra = params
    rng = np.random.default_rng(seed); n = len(codes)
    u1 = rng.random(n); u2 = rng.random(n)
    keep = np.ones(n, bool); bad = False
    for i in range(n):
        if i == 0 or codes[i] != codes[i-1]: bad = False
        if bad:
            if u2[i] < pbg: bad = False
        else:
            if u2[i] < pgb: bad = True
        d = db if bad else dg
        if u1[i] < d: keep[i] = False
    return keep
if __name__ == '__main__':
    import itertools
    p = pd.read_parquet('train_pings.parquet', columns=['ship_id','ts']).drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts'])
    ids = p.ship_id.unique()[:3000]; p = p[p.ship_id.isin(ids)].reset_index(drop=True)
    codes = pd.factorize(p.ship_id)[0]; ts = p.ts.values
    tq = np.array([4.6, 7.8, 14.0, 25.2, 43.0, 59.9, 119.3, 408.3])
    best = []
    for pgb, pbg, dg, db in itertools.product([0.01,0.02,0.04],[0.1,0.2,0.4],[0.1,0.25,0.4],[0.5,0.8,0.95]):
        keep = degrade_keep(codes, ts, (pgb,pbg,dg,db,0), 0)
        q = p[keep].copy(); dt = q.groupby('ship_id').ts.diff().dropna()/60
        qq = dt.quantile([.1,.25,.5,.75,.9,.95,.99,.999]).values
        err = np.abs(np.log(qq/tq)).mean(); n = keep.sum()/3000
        best.append((err, pgb,pbg,dg,db, round(n,1), (dt>60).mean().round(3)))
    best.sort(); [print(b) for b in best[:6]]
