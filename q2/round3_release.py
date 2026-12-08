"""Locked point, interval and risk adapters shared by the sweep and recipe evaluator."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from shared.contract_config import PROJECT_ROOT
from q2.round3_heads import ChemistryKernel,aux_oof,risk_blend,FINE
from q2.round2_settings import untempered_style_probs
from q2.r3_honest import HonestCalibration
from q2.multitask_models import _fit_temperature,_safe_log_probs
SPEC=PROJECT_ROOT/'outputs/q2/round3/lock.json'
def spec():
    return json.loads(SPEC.read_text(encoding='utf8'))
class Release:
    def fit(self,x,y,fine,cols,bundle,head,seed):
        self.config=spec();self.head=head;self.bundle=bundle
        self.aux=ChemistryKernel().fit(x,y,fine,cols)
        w=self.config['style_weight']
        aux=aux_oof(x,y,fine,cols,seed,{0.:bundle.inner_oof_by_rate[0.]})[0.]
        raw=(1-w)*bundle.inner_oof_by_rate[0.]['p_fine_raw']+w*aux['style']
        self.temperature=_fit_temperature(_safe_log_probs(raw),np.array([FINE.index(c) for c in fine]))
        self.honest=HonestCalibration().fit(x,y,fine,cols,seed,marginal=self.config['marginal_factor'],joint=self.config['joint_factor'])
        return self
    def point(self,x,z):
        base=z;z=dict(z);a=self.aux.predict(x)
        only=~np.isfinite(x[:,~self.aux.basic]).any(1);w=self.config['style_weight']
        p=(1-w)*untempered_style_probs(z['p_fine'],self.bundle.style_clean.temperature_)+w*a['style']
        z['p_fine']=softmax(_safe_log_probs(p)/self.temperature,axis=1);z['p_fine'][only]=base['p_fine'][only]
        wy=self.config['basic_sens_weight']*only[:,None]
        z['y_sens']=(1-wy)*z['y_sens']+wy*a['sens']
        # The weights depend only on observed measurements and fixed thresholds.
        rate=np.mean(~np.isfinite(x),axis=1)
        weight=np.where(only,self.config['basic_risk_weight'],np.where(rate>=.20,self.config['masked_risk_weight'],0.))
        _,_,p5=self.head.predict(base)
        p5=(1-weight[:,None])*p5+weight[:,None]*a['risk'][:,:5]
        component=self.head.models_[0].predict_proba(p5)
        risk=(1-weight)*component+weight*a['risk'][:,5]
        return z,risk,component,p5
