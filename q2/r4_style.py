"""Nonlinear one-vs-rest style margins with beer-balanced augmentation weights."""
import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from q2.r4_dropout import DropExpert
from q2.r4_conditional import Conditional
from q2.r4_caldata import FINE
from shared.data_loader import generate_mcar_mask,apply_mask
class MarginStyle(DropExpert):
 def fit(self,x,y,fi,cols,seed):
    self.c=Conditional().fit(x,y,fi,cols);parts=[];yi=np.array([FINE.index(f) for f in fi])
    for r,m in [(0.,0),(.3,0),(.5,0),(.7,0),(.7,1),('basic',0)]:
        mask=~np.isfinite(x)|~self.c.b if r=='basic' else generate_mcar_mask(~np.isfinite(x),r,m,extra_seed_offset=seed+411)
        parts.append(self.features(apply_mask(x,mask)))
    z=np.vstack(parts);vec=np.tile(yi,len(parts));self.models=[];self.p=(np.bincount(yi,minlength=len(FINE))+.5)/(len(fi)+.5*len(FINE))
    for j in range(len(FINE)):
        b=vec==j
        model=None
        if np.unique(b).size==2:
            model=SVC(C=5.,gamma='scale',random_state=seed,class_weight={0:1.,1:min(6.,(1-self.p[j])/self.p[j])})
            model.fit(z,b.astype(int),sample_weight=np.ones(len(z))/len(parts))
        self.models.append(model)
    return self
 def predict(self,x):
    z=self.features(x);l=np.column_stack([m.decision_function(z) if m else np.full(len(x),-5.) for m in self.models])
    return dict(style=softmax(2.8*l+.55*np.log(self.p),axis=1),sens=np.zeros((len(x),50)),risk=np.zeros((len(x),6)))
