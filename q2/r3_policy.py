"""Class-conditional shrinkage estimates; only true styles of training beers are used."""
import numpy as np
from shared.contract_config import COARSE_MAP_Q2_22,DEFECT_5_SENSORY,SENS_50
from q2.round3_heads import FINE
class StylePrior:
    def fit(self,y,styles):
        ix=[SENS_50.index(n) for n in DEFECT_5_SENSORY]
        flags=(y[:,ix]>1);out=np.column_stack([y,flags,flags.any(1)])
        self.means=[]
        for s in FINE:
            a=styles==s;c=[COARSE_MAP_Q2_22[v]==COARSE_MAP_Q2_22[s] for v in styles]
            parent=(out[c].sum(0)+8*out.mean(0))/(sum(c)+8)
            self.means.append((out[a].sum(0)+4*parent)/(sum(a)+4))
        self.means=np.stack(self.means);return self
    def predict(self,p):return p@self.means
