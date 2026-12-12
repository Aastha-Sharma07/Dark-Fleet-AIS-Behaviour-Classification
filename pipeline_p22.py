"""Dark Fleet pipeline.  Run in the data folder (next to F_*.pkl, prep.py).
  python pipeline.py cv      # geography-split CV: baseline vs noise-cleaned, writes noise_w.npy
  python pipeline.py submit  # noise-clean -> train -> pseudo-label BB -> retrain -> submission.csv
"""
import sys, os, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score
from prep import load, feature_cols
FS = 'mild' if os.path.exists('drop_extra.json') else 'full'

mode = sys.argv[1] if len(sys.argv) > 1 else 'cv'
THR = 0.70          # drop-weight a row if model is this confident AND disagrees with its label
NOISY_W = 0.10      # weight for suspected-noisy rows
PL_THR = 0.85       # pseudo-label confidence threshold
PL_CAP = 2000       # max pseudo-labels per class
PL_W = 0.7          # pseudo-label sample weight
ROUNDS = 1          # pseudo-label rounds

Ftr, Fte, Fun, y = load()
assert y.notna().all(), 'some train ships have no label'
copies = [Ftr] + [pd.read_pickle(f).reindex(Ftr.index) for f in
                  ['F_train_aug1.pkl', 'F_train_aug2.pkl', 'F_train_aug3.pkl'] if os.path.exists(f)]
print('train copies:', len(copies))
cols = feature_cols(Ftr)
classes = sorted(y.unique()); cmap = {c: i for i, c in enumerate(classes)}; K = len(classes)
yi = y.map(cmap).values; N = len(Ftr)
grp = pd.qcut(Ftr.lat_med.rank(method='first'), 5, labels=False).values   # geography folds

def params(n, lr):
    return dict(n_estimators=n, learning_rate=lr, num_leaves=15, min_child_samples=25, subsample=0.7,
                subsample_freq=1, colsample_bytree=0.4, reg_lambda=3, max_bin=63, verbose=-1,
                n_jobs=-1, class_weight='balanced')

def stack(idx, w):
    X = pd.concat([c[cols].iloc[idx] for c in copies], ignore_index=True)   # original + degraded copies
    k = len(copies)
    return X, np.tile(yi[idx], k), np.tile(w[idx], k)

def fit(X, yv, w, n, lr, seed=0):
    return lgb.LGBMClassifier(**params(n, lr), random_state=seed).fit(X, yv, sample_weight=w)

def mf1(yt, pr): return f1_score(yt, pr.argmax(1), average='macro')

def cv_pass(w, n=150, lr=0.1):
    oof = np.zeros((N, K)); val = copies[1] if len(copies) > 1 else copies[0]   # validate on a degraded copy
    for g in range(5):
        t = time.time(); tr = np.where(grp != g)[0]; va = np.where(grp == g)[0]
        X, yv, wv = stack(tr, w); m = fit(X, yv, wv, n, lr)
        oof[va] = m.predict_proba(val[cols].iloc[va])
        print(f'  fold {g} macroF1 {mf1(yi[va], oof[va]):.4f}  {time.time()-t:.0f}s', flush=True)
    return oof

def noise_weights(oof):
    noisy = (oof.argmax(1) != yi) & (oof.max(1) > THR)
    print(f'  suspected noisy: {noisy.mean():.3f} ({noisy.sum()} ships)')
    return np.where(noisy, NOISY_W, 1.0)

if mode == 'cv':
    print('baseline (all labels trusted)'); w0 = np.ones(N); oof0 = cv_pass(w0)
    print('baseline OOF macroF1', round(mf1(yi, oof0), 4))
    w1 = noise_weights(oof0); np.save('noise_w.npy', w1); np.save('oof_base.npy', oof0)
    print('noise-cleaned'); oof1 = cv_pass(w1)
    print('cleaned  OOF macroF1', round(mf1(yi, oof1), 4), '(validated against raw noisy labels)')
    print(pd.Series(f1_score(yi, oof1.argmax(1), average=None), index=classes).round(3).sort_values())

elif mode == 'submit':
    if os.path.exists('noise_w.npy'): w = np.load('noise_w.npy'); print('using noise_w.npy')
    else:
        print('computing OOF for noise cleaning'); w = noise_weights(cv_pass(np.ones(N)))
    X, yv, wv = stack(np.arange(N), w)
    pseudo_X = None; ps = None
    for r in range(ROUNDS + 1):
        t = time.time()
        if pseudo_X is not None:
            XX = pd.concat([X, pseudo_X], ignore_index=True); yy = np.r_[yv, pseudo_y]; ww = np.r_[wv, np.full(len(pseudo_y), PL_W)]
        else: XX, yy, ww = X, yv, wv
        m = fit(XX, yy, ww, 200, 0.1, seed=r+122)
        pun = m.predict_proba(Fun[cols]); pte = m.predict_proba(Fte[cols])
        print(f'round {r}: train rows {len(yy)}  {time.time()-t:.0f}s', flush=True)
        conf = pun.max(1); lab = pun.argmax(1); keep = []
        for k in range(K):
            ix = np.where((lab == k) & (conf >= PL_THR))[0]
            keep.append(ix[np.argsort(-conf[ix])][:PL_CAP])
        keep = np.concatenate(keep); pseudo_X = Fun[cols].iloc[keep]; pseudo_y = lab[keep]
        print('  pseudo-labels:', len(keep), dict(zip(classes, np.bincount(pseudo_y, minlength=K))))
    np.save('test_probs_p22_' + FS + '.npy', pte)
    sub = pd.DataFrame({'id': Fte.index.values, 'label': np.array(classes)[pte.argmax(1)]})
    ss = pd.read_csv('sample_submission.csv')
    assert set(sub.id) == set(ss.iloc[:, 0]) and len(sub) == 15000, 'id mismatch with sample_submission'
    sub.to_csv('submission_p22_' + FS + '.csv', index=False)
    print('wrote submission.csv'); print(sub.label.value_counts())
