import sys, gc, numpy as np, pandas as pd, time
from dfeat import *
name, region = sys.argv[1], sys.argv[2]
T = load_tables()
cols = ['ship_id','ts','lat','lon','sog','cog','heading','rot','nav_status','draught','msg_type','receiver','rssi','ais_class','dim_bow','dim_stern','destination','wind_speed','wave_height','current_speed','current_dir','depth_m','dist_shore_km','is_night','firmware']
P = pd.read_parquet(f'{name}_pings.parquet', columns=cols)
P = P.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
if len(sys.argv) > 3:
    from degrade import degrade_keep
    seed = int(sys.argv[3]); codes0 = pd.factorize(P.ship_id)[0]
    keep = degrade_keep(codes0, P.ts.values, (0.04, 0.2, 0.25, 0.8, 0), seed)
    P = P[keep].reset_index(drop=True); name_out = f'{name}_aug{seed}'
else:
    name_out = name
ids = P.ship_id.unique(); print(name, len(ids), 'ships', len(P), 'pings', flush=True)
outs = []; t=time.time()
for k in range(0, len(ids), 4000):
    sub = P[P.ship_id.isin(ids[k:k+4000])].copy()
    outs.append(build_features(sub, region, T, verbose=False)); del sub; gc.collect()
    print(' chunk', k, round(time.time()-t), 's', flush=True)
out = pd.concat(outs); assert (out.index.values == ids).all()
lean = P[['ship_id','ts','lat','lon','sog']].copy(); lean['c'] = pd.factorize(lean.ship_id)[0]
del P; gc.collect()
pf = pair_features(lean, out, T, region)
out = pd.concat([out, pf], axis=1)
out.to_pickle(f'F_{name_out}.pkl'); print('saved', out.shape, round(time.time()-t), 's')
