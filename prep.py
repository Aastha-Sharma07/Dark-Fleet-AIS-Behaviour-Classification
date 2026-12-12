import numpy as np, pandas as pd
def load():
    Ftr=pd.read_pickle('F_train.pkl'); Fte=pd.read_pickle('F_test.pkl'); Fun=pd.read_pickle('F_unlabelled.pkl')
    lab=pd.read_csv('train_labels.csv').set_index('ship_id').label
    y=lab.reindex(Ftr.index)
    return Ftr,Fte,Fun,y
DROP_ALWAYS=['lat_med','lon_med','t0','t1','rh_last_days','rh_first_days','pc_since_last','lic_days_left','lic_days_since_start']  # absolute place/time -> sea specific
DROP_SAMPLING=['q10_dt','q50_dt','q90_dt','mx_dt','m_dt','sd_dt','biggap_over_med','m_turn_rate','sd_turn_rate','mx_turn_rate','q10_turn_rate','q50_turn_rate','q90_turn_rate',
               'sd_imp_ratio','q10_imp_ratio','q50_imp_ratio','q90_imp_ratio','mx_imp','dest_progress']
def feature_cols(F):
    return [c for c in F.columns if c not in DROP_ALWAYS and c not in DROP_SAMPLING]


import json as _j, os as _o
_old_fc = feature_cols
def feature_cols(F):
    ex = set(_j.load(open('drop_extra.json'))) if _o.path.exists('drop_extra.json') else set()
    return [c for c in _old_fc(F) if c not in ex]
