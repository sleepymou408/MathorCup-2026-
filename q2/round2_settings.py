"""Locked Round-2 deployment choices from the Rep-0 development screens."""
import numpy as np
from scipy.special import softmax
from q2.conformal_engine import APSStyleConformal, MaskConditionalConformalRegressor
from q2.union_risk import UnionRiskFusion

CP_OPTIONS = dict(mode="local",use_intensity=True,sd_penalty=.8,joint_mix=.33)


def regression_calibrator(seed):
    return MaskConditionalConformalRegressor(seed=seed,**CP_OPTIONS)


def style_calibrator(seed):
    return APSStyleConformal(seed=seed,raps=True,position=.5,prediction_position=.20,
                             tune_divisor=5,tune_temperature=True,high_rate_position=.10)


def untempered_style_probs(probs, temperature):
    """Undo the point classifier temperature for the separate RAPS fit."""
    return softmax(np.log(np.clip(probs,1e-30,1.))*temperature,axis=1)


def production_risk(bundle, y_union_train, columns, seed, *, triage_oof=False):
    return UnionRiskFusion("fault_en",seed).fit(
        bundle.inner_oof_by_rate,y_union_train,columns,calibrate_triage=triage_oof)
