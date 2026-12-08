"""Round 4 production adapter. Point estimates and calibration predictors fit only their own beers."""
import json
from pathlib import Path
import numpy as np
from shared.contract_config import OUTPUT_Q2_DIR
from q2.round3_release import Release as Round3,spec as spec3
from q2.round3_heads import ChemistryKernel,aux_oof,FINE
from q2.multitask_models import _fit_temperature,_safe_log_probs
from q2.r4_cal import CrossSets
from q2.r4_heads import TaskKernel
from q2.r4_conditional import Conditional
from q2.r4_dropout import DropExpert
LOCK=OUTPUT_Q2_DIR/'round4/lock.json'
def spec():return json.loads(LOCK.read_text(encoding='utf8'))
class Release:
 def fit_point(self,x,y,fine,cols,bundle,head,seed,cfg):
    self.config=cfg;self.head=head;self.bundle=bundle
    p=Round3();p.config=spec3();p.bundle=bundle;p.head=head;p.aux=ChemistryKernel().fit(x,y,fine,cols)
    b=bundle.inner_oof_by_rate[0.];w=p.config['style_weight'];aux=aux_oof(x,y,fine,cols,seed,{0.:b})[0.]
    p.temperature=_fit_temperature(_safe_log_probs((1-w)*b['p_fine_raw']+w*aux['style']),np.array([FINE.index(c) for c in fine]));self.old=p
    self.task=TaskKernel().fit(x,y,fine,cols);self.cond=Conditional().fit(x,y,fine,cols);self.drop=DropExpert().fit(x,y,fine,cols,seed)
    return self
 def fit(self,x,y,fine,cols,bundle,head,seed):
    cfg=spec();self.fit_point(x,y,fine,cols,bundle,head,seed,cfg)
    self.honest=CrossSets().fit(x,y,fine,cols,seed,cfg['cal']);return self
 def point(self,x,z):
    old,r,_,p5=self.old.point(x,z);res=dict(old)
    task=self.task.predict(x);cond=self.cond.predict(x);drop=self.drop.predict(x);cfg=self.config['point']
    only=task['only'];rate=np.mean(~np.isfinite(x),axis=1)
    ws=cfg['sens_drop'];res['y_sens']=(1-ws)*old['y_sens']+ws*drop['sens']
    # All row-level gates use observed chemistry availability only.
    st=np.where(only,cfg['basic_style'],np.where(rate<.62,cfg['normal_style'],0.))[:,None]
    res['p_fine']=(1-st)*old['p_fine']+st*task['style']
    tail=cfg['marker']*task['observed'];tmp=p5.copy()
    tmp[:,:4]=(1-tail)*p5[:,:4]+tail*task['direct']
    r=np.clip(r+.62*np.sum(tmp-p5,axis=1),.001,.999)
    v=np.where((rate>=.40)&~only,cfg['high_risk'],0.)
    p5=(1-v[:,None])*tmp+v[:,None]*cond['risk'][:,:5]
    r=(1-v)*r+v*cond['risk'][:,5]
    return res,r,self.head.models_[0].predict_proba(p5),p5
