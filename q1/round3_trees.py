"""Multitask trees on calibrated measurement panels; panel labels are training targets only."""
from shared.contract_config import DATA_DIR
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from q1.round3_cv import ROOT,LOG10_37,IDENTITY_33,BASIC,EST,FAULT,HOPS,Transform,TARGETS
def additional_targets():
    d=pd.read_csv(DATA_DIR/'4.csv').sort_values('beer')
    return d.drop(columns=['beer','beer_id','tasting_category_fine']).to_numpy()
def predict(x,y,labels,columns,tr,te,base,seed):
    t=Transform().fit(x[tr],columns);z=t.apply(x[tr])[2];v=t.apply(x[te])[2]
    panel=np.array([c in (LOG10_37+IDENTITY_33+['esters_sum','sulfur_sum','aroma_hops_sum','acids_sum']) for c in columns])
    p=[]
    for f in (np.ones(len(columns),bool),panel):
        for multi in (True,False):
            if multi:
                aug=np.column_stack((y[tr],labels[tr]))
                fit=ExtraTreesRegressor(n_estimators=240,max_features=.68,min_samples_leaf=2,n_jobs=1,random_state=seed).fit(z[:,f],aug)
                pred=fit.predict(v[:,f])[:,:y.shape[1]]
            else:
                pred=np.column_stack([ExtraTreesRegressor(n_estimators=140,max_features=.68,min_samples_leaf=2,n_jobs=1,random_state=seed).fit(z[:,f],yy).predict(v[:,f]) for yy in y[tr].T])
            p.append(pred)
    trees=sum(p)/4
    return {'multi_tree':trees,'tree_kernel':.42*trees+.31*base['LGBM']+.27*base['stack'],
            'tree_boost':.55*trees+.25*base['LGBM']+.20*base['XGB']}
