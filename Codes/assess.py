from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit, logit
from scipy.optimize import minimize

base = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv)>1 else base/'final_holdout_predictions.xlsx'
data = pd.read_excel(source)
labels = data.pivot(index='Input_row_1_based',columns='Model',values='Target')
assert labels.shape == (368,8) and labels.notna().all().all() and labels.nunique(axis=1).eq(1).all()
assert labels.iloc[:,0].sum()==204 and data.Run_ID.nunique()==1

def logistic(y, X, offset=0):
    def loss(b):
        z = X@b + offset
        return np.sum(np.logaddexp(0,z)-y*z), X.T@(expit(z)-y)
    result = minimize(loss,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-7})
    if max(abs(result.jac))>1e-4:
        raise RuntimeError(result.message)
    mu=expit(X@result.x+offset)
    cov=np.linalg.inv(X.T@((mu*(1-mu))[:,None]*X))
    return result.x, np.sqrt(np.diag(cov))

def diagnostics(p,y,eps):
    z=logit(np.where(p==0,eps,np.where(p==1,1-eps,p)))
    one=np.ones(len(y))
    a,sa=logistic(y,one[:,None],z)
    b,sb=logistic(y,np.column_stack([one,z]))
    return [a[0],a[0]-1.96*sa[0],a[0]+1.96*sa[0],b[1],b[1]-1.96*sb[1],b[1]+1.96*sb[1]]

def basis(x, knots):
    a,b,c=knots
    cubic=lambda t: np.maximum(t,0)**3
    h=(cubic(x-a)-(c-a)/(c-b)*cubic(x-b)+(b-a)/(c-b)*cubic(x-c))/(c-a)**2
    return np.column_stack([np.ones(len(x)),x,h])

fig,axes=plt.subplots(2,4,figsize=(12,6.6),sharex=True,sharey=True,layout='constrained')
cols=['Intercept','Intercept low','Intercept high','Slope','Slope low','Slope high']
rows=[]; sensitivity=[]; curves=[]
groups=data.loc[data.Model!='Ridge Classifier'].groupby('Model',sort=False)
for ax,(name,g) in zip(axes.flat,groups):
    p=g.Probability.to_numpy();y=g.Target.to_numpy()
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    rows.append([name,np.mean((p-y)**2),*diagnostics(p,y,1e-6)])
    if np.any((p==0)|(p==1)):
        for eps in [1e-4,1e-6,1e-8]:
            sensitivity.append([name,eps,*diagnostics(p,y,eps)])
    knots=np.quantile(p,[.1,.5,.9])
    beta,_=logistic(y,basis(p,knots))
    discrete=len(np.unique(p))<20
    grid=np.unique(p) if discrete else np.linspace(min(p),max(p),200)
    observed=expit(basis(grid,knots)@beta)
    curves.extend(zip([name]*len(grid),grid,observed))
    ax.plot([0,1],[0,1],'--',color='.6',lw=1)
    ax.plot(grid,observed,'o' if discrete else '-',color='#12597a',ms=4,lw=2)
    ax.plot(p,np.full(len(p),-.025),'|',color='#12597a',alpha=.18,ms=4)
    ax.set(title=name,xlim=(-.035,1.035),ylim=(-.045,1.035),aspect='equal')
axes.flat[-1].axis('off')
fig.supxlabel('Predicted probability');fig.supylabel('Estimated observed proportion')
fig.savefig(base/'smoothed_calibration.png',dpi=300)
metrics=pd.DataFrame(rows,columns=['Model','Brier',*cols])
with pd.ExcelWriter(base/'calibration_diagnostics.xlsx') as w:
    metrics.to_excel(w,'Diagnostics',index=False)
    pd.DataFrame(sensitivity,columns=['Model','Epsilon',*cols]).to_excel(w,'Endpoint sensitivity',index=False)
    pd.DataFrame(curves,columns=['Model','Probability','Fitted proportion']).to_excel(w,'Smooth estimates',index=False)
print(metrics.round(3).to_string(index=False));print(sensitivity)
