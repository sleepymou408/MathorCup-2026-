"""Independent calibration model for uncertainty sets and operational triage.

The primary point estimates can use all outer-training IDs. The model defining
sets only uses proper-fit IDs. Quantiles use reserved calibration beers. The
reported interval contains the independent set and the primary point estimate.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from shared.contract_config import MISSING_RATES,CONFORMAL_ALPHA,COARSE_MAP_Q2_22,DEFECT_5_SENSORY,SENS_50
from shared.data_loader import apply_mask,generate_mcar_mask,compute_fold_spearman_matrix,compute_louvain_from_matrix
from q2.multitask_models import fit_fold_pipeline,predict_fold_bundle
from q2.round2_settings import regression_calibrator,style_calibrator,untempered_style_probs
from q2.eval_instrument_block_missing import reg_oof,BASIC
from q2.metrics_utils import CORE_40_IDX
from q2.conformal_engine import _q,_ordered,_bucket,MondrianRiskTriage
from q2.eb_defect_risk import GeneralizedNoisyOR
from scipy.stats import spearmanr
FINE=sorted(COARSE_MAP_Q2_22)
COARSE=sorted(set(COARSE_MAP_Q2_22.values()))
DI=[SENS_50.index(c) for c in DEFECT_5_SENSORY]
def graph(x,cols,seed):
    r=compute_fold_spearman_matrix(x)
    return r,compute_louvain_from_matrix(r,cols,threshold=.4,seed=seed)
def make_bundle(x,y,fine,cols,seed):
    r,g=graph(x,cols,seed)
    return fit_fold_pipeline(x,~np.isfinite(x),y,fine,(y[:,DI]>1).astype(int),cols,FINE,COARSE,r,g,mode='A3',seed=seed)
def joint_scale(cp,z):
    u=np.sqrt(z['var_imp']@cp.W_feat_.T);a,k=cp.joint_coef_
    scale=cp.sigma0_+cp.kappa_*u+cp.intensity_coef_*np.maximum(z['y_sens'],0)+cp.sd_coef_*z['sd_ens']
    return scale,((1-cp.joint_mix)*(a+k*u)+cp.joint_mix*scale)[:,CORE_40_IDX]
def policy_split(n,positive,seed):
    t,c=train_test_split(np.arange(n),test_size=.40,random_state=seed+271,stratify=positive)
    if set(t)&set(c) or len(np.unique(np.r_[t,c]))!=n:raise RuntimeError('Overlapping calibration IDs')
    return t,c

class HonestCalibration:
    def fit(self,x,y,fine,cols,seed,*,marginal=1.025,joint=1.06):
        self.cols=cols;self.marginal=marginal;self.joint=joint
        binary=(y[:,DI]>1).any(1).astype(int)
        t,c=policy_split(len(y),binary,seed)
        self.fit_ids_,self.cal_ids_=t,c
        self.model=make_bundle(x[t],y[t],fine[t],cols,seed+5)
        b=self.model.inner_oof_by_rate
        self.cp=regression_calibrator(seed).fit(reg_oof(self.model),self.model.W_sens,core_idx=CORE_40_IDX)
        ids=np.array([FINE.index(n) for n in fine])
        self.aps=style_calibrator(seed).fit({r:dict(y_true_idx=ids[t],probs=z['p_fine_raw'],sample_id=t) for r,z in b.items()})
        self.scorer=GeneralizedNoisyOR(l2=.05).fit(np.vstack([b[r]['p_def5_base'] for r in (0.,.5)]),np.tile(binary[t],2))
        self.qt={};self.qa={};self.tri_buckets={}
        self.basic=np.array([k not in BASIC for k in cols])
        self.plain={}
        for rate in list(MISSING_RATES)+['basic']:
            r=.7 if rate=='basic' else rate
            mask=(~np.isfinite(x[c])|self.basic if rate=='basic' else generate_mcar_mask(~np.isfinite(x[c]),rate,0,extra_seed_offset=seed+19))
            z=predict_fold_bundle(self.model,apply_mask(x[c],mask))
            sc,sj=joint_scale(self.cp,z)
            e=abs(y[c]-z['y_sens']);self.qt[rate]=(_q(e/sc,CONFORMAL_ALPHA),_q((e[:,CORE_40_IDX]/sj).max(1),CONFORMAL_ALPHA))
            self.plain[rate]=_q(e,CONFORMAL_ALPHA)
            p=self.probs(z)
            order,_,mass=_ordered(p);_,mass=self.aps._tempered_mass(mass)
            pos=np.argmax(order==ids[c,None],axis=1)
            scores=mass.cumsum(1)-(1-self.aps.position)*mass+self.aps.lambda_*np.maximum(0,np.arange(1,mass.shape[1]+1)-self.aps.k_reg_)
            self.qa[rate]=_q(scores[np.arange(len(c)),pos],CONFORMAL_ALPHA)
            if rate!='basic':self.tri_buckets[r]=dict(p_oof=self.scorer.predict_proba(z['p_def5_base']),y_true=binary[c])
        self.tri=MondrianRiskTriage().fit(self.tri_buckets)
        return self
    def probs(self,z):
        return untempered_style_probs(z['p_fine'],self.model.style_clean.temperature_)
    def predict(self,x,main,r):
        z=predict_fold_bundle(self.model,x)
        basic_rows=np.isnan(x[:,self.basic]).all(1)
        key='basic' if basic_rows.all() else _bucket(r)
        sc,sj=joint_scale(self.cp,z);q,qj=self.qt[key]
        if basic_rows.any() and not basic_rows.all():
            q=np.where(basic_rows[:,None],self.qt['basic'][0],q)
            qj=np.where(basic_rows[:,None],self.qt['basic'][1],qj)
        ctr=z['y_sens'];yc=main['y_sens']
        h=self.marginal*sc*q;hj=np.maximum(sc[:,CORE_40_IDX]*q[CORE_40_IDX]*self.marginal,self.joint*sj*qj)
        def bounds(c,h,p):return np.minimum(c-h,p),np.maximum(c+h,p)
        lo,hi=bounds(ctr,h,yc);jl,ju=bounds(ctr[:,CORE_40_IDX],hj,yc[:,CORE_40_IDX])
        intervals=dict(lower=lo,upper=hi,width=hi-lo,joint_lower=jl,joint_upper=ju,joint_width=ju-jl,scale=sc)
        p=self.probs(z);ordr,_,mass=_ordered(p);_,mass=self.aps._tempered_mass(mass)
        position=self.aps.high_rate_position if _bucket(r)==.7 else self.aps.prediction_position
        score=mass.cumsum(1)-(1-position)*mass+self.aps.lambda_*np.maximum(0,np.arange(1,mass.shape[1]+1)-self.aps.k_reg_)
        mask=score<=np.where(basic_rows[:,None],self.qa['basic'],self.qa[key]);mask[:,0]=True
        sets=[o[m] for o,m in zip(ordr,mask)]
        return intervals,dict(sets=sets,set_sizes=np.array([len(a) for a in sets])),self.scorer.predict_proba(z['p_def5_base']),ctr,key
    def evaluate(self,itv,ctr,key,main,y):
        c=CORE_40_IDX
        e=abs(main['y_sens']-y)
        covered=(itv['lower']<=y)&(y<=itv['upper']);jc=(itv['joint_lower']<=y[:,c])&(y[:,c]<=itv['joint_upper'])
        return dict(marginal_coverage_core40=covered[:,c].mean(),marginal_coverage_full50=covered.mean(),
                joint_coverage_core40=jc.all(1).mean(),mean_piw_core40=itv['width'][:,c].mean(),
                mean_piw_full50=itv['width'].mean(),mean_joint_piw_core40=itv['joint_width'].mean(),
                width_error_spearman_core40=spearmanr(itv['width'][:,c].ravel(),e[:,c].ravel()).statistic,
                plain_cp_coverage_core40=(abs(y[:,c]-ctr[:,c])<=self.plain[key][c]).mean(),
                plain_cp_piw_core40=2*self.plain[key][c].mean())
