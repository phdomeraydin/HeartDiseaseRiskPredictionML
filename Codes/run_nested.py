import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
import augmentation_core as core

def evaluate(task):
    name, fold, X, y, train, valid = task
    model, _ = core.model_specs()[name]
    grid = core.compact_repeated_grids()[name]
    rows = []
    for arm, ratio, empirical in [('None',0,False),('Zero',.5,False),('Training minimum',.5,True)]:
        estimator = core.ClinicalEstimator(model=model, ratio=ratio, empirical_lower=empirical)
        search = GridSearchCV(estimator,grid,cv=StratifiedKFold(3,shuffle=True,random_state=42),
                              scoring='roc_auc',n_jobs=1,error_score='raise')
        search.fit(X.iloc[train],y.iloc[train])
        fitted = search.best_estimator_
        prob = fitted.predict_proba(X.iloc[valid])[:,1] if hasattr(fitted,'predict_proba') else None
        score = prob if prob is not None else fitted.decision_function(X.iloc[valid])
        scaler = fitted.preprocessor_.named_transformers_['numeric']
        rows.append(dict(Model=name,Fold=fold,Arm=arm,AUC=roc_auc_score(y.iloc[valid],score),
                         Brier=brier_score_loss(y.iloc[valid],prob) if prob is not None else np.nan,
                         Parameters=json.dumps(search.best_params_),Oldpeak_mean=scaler.mean_[-1],
                         Oldpeak_scale=scaler.scale_[-1],Observed_min=X.iloc[train].oldpeak.min()))
    return rows

def main():
    X, _, y, _ = core.split_data(core.load_data())
    X = core.cleaned_features(X)
    folds = list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    tasks = [(name,i,X,y,t,v) for name in core.model_specs() for i,(t,v) in enumerate(folds,1)]
    with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as pool:
        rows = [r for group in pool.map(evaluate,tasks) for r in group]
    scores = pd.DataFrame(rows)
    means = scores.groupby(['Model','Arm'])[['AUC','Brier']].mean()
    with pd.ExcelWriter(Path(__file__).with_name('augmentation_results.xlsx')) as w:
        means.to_excel(w,sheet_name='Five fold means')
        scores.to_excel(w,sheet_name='Outer fold scores',index=False)
    print(means.unstack().round(5).to_string())
if __name__=='__main__':
    main()
