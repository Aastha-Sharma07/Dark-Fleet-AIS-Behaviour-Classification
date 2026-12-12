import sys, os, numpy as np, pandas as pd, xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from prep import load, _old_fc
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PL_THR, PL_CAP, PL_W, ROUNDS = 0.60, 2000, 0.7, 1
Ftr, Fte, Fun, y = load()
copies = [Ftr] + [pd.read_pickle(f).reindex(Ftr.index) for f in
                  ['F_train_aug1.pkl', 'F_train_aug2.pkl', 'F_train_aug3.pkl'] if os.path.exists(f)]
cols = _old_fc(Ftr)
classes = sorted(y.unique()); K = len(classes)
yi = y.map({c: i for i, c in enumerate(classes)}).values
w = np.load('noise_w.npy')
X = pd.concat([c[cols] for c in copies], ignore_index=True)
yv = np.tile(yi, len(copies)); wv = np.tile(w, len(copies))

def fit(X, yy, ww):
    sw = compute_sample_weight('balanced', yy) * ww
    m = xgb.XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, subsample=0.7, colsample_bytree=0.4,
                          reg_lambda=3, max_bin=63, tree_method='hist', n_jobs=-1, random_state=SEED,
                          objective='multi:softprob')
    return m.fit(X, yy, sample_weight=sw)

pseudo_X = None
for r in range(ROUNDS + 1):
    if pseudo_X is not None:
        XX = pd.concat([X, pseudo_X], ignore_index=True); yy = np.r_[yv, pseudo_y]; ww = np.r_[wv, np.full(len(pseudo_y), PL_W)]
    else: XX, yy, ww = X, yv, wv
    m = fit(XX, yy, ww)
    pun = m.predict_proba(Fun[cols]); pte = m.predict_proba(Fte[cols])
    print('round', r, 'rows', len(yy), flush=True)
    conf = pun.max(1); lab = pun.argmax(1); keep = []
    for k in range(K):
        ix = np.where((lab == k) & (conf >= PL_THR))[0]
        keep.append(ix[np.argsort(-conf[ix])][:PL_CAP])
    keep = np.concatenate(keep); pseudo_X = Fun[cols].iloc[keep]; pseudo_y = lab[keep]
np.save(f'test_probs_xgb_s{SEED}_full.npy', pte)
print('saved', pte.shape)
