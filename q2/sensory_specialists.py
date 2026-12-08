"""Two fold-trained experts for each of the 50 panel targets."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

from q2.panel import PANEL44
from shared.contract_config import RUBRIC_BLOCKS, SENS_50

EXPERTS = ("svr44", "block44")


class SensorySpecialists:
    def __init__(self, columns, n_trees, seed, copies):
        self.p = len(columns)
        self.panel = [columns.index(c) for c in PANEL44]
        self.n_trees, self.seed, self.copies = n_trees, seed, copies

    def fit(self, x, y):
        self.train_z = x[:, -self.p:][:, self.panel]
        # An RBF Gram matrix is shared across targets. Each epsilon-SVR has its own loss.
        self.gamma = 0.65 / len(self.panel)
        gram = rbf_kernel(self.train_z, gamma=self.gamma)
        self.svrs = [SVR(C=1.5/self.copies, epsilon=0.1, kernel="precomputed").fit(gram,y[:,j])
                     for j in range(y.shape[1])]
        self.trees = []
        for j, names in enumerate(RUBRIC_BLOCKS.values()):
            ix = [SENS_50.index(c) for c in names]
            model = ExtraTreesRegressor(n_estimators=max(48, self.n_trees//2), max_features=0.5,
                                        min_samples_leaf=2, n_jobs=1, random_state=self.seed+10+j)
            self.trees.append((ix, model.fit(self.train_z, y[:, ix])))
        return self

    def predict(self, x):
        z = x[:, -self.p:][:, self.panel]
        gram = rbf_kernel(z, self.train_z, gamma=self.gamma)
        svr = np.column_stack([model.predict(gram) for model in self.svrs])
        trees = np.empty((len(z), len(SENS_50)))
        for ix, model in self.trees:
            trees[:, ix] = model.predict(z)
        return svr, trees

