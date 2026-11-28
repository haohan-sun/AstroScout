"""Optional gradient-boosted masked classifier for matched AEA comparisons."""
from __future__ import annotations
import numpy as np

class BoostClassifier:
    def __init__(self,model):
        self.model=model
        self.nclass=int(model.n_classes_)
        self.validation_history=model.evals_result()["validation_0"]["mlogloss"]
    def predict(self,x):
        x=np.asarray(x,np.float32)
        raw=self.model.predict(x.reshape(-1,x.shape[-1]),output_margin=True)
        return raw.reshape(*x.shape[:-1],self.nclass)
    def save(self,path):
        self.model.save_model(str(path))

def fit_boost(x,y,vx,vy,weights,seed,nclass):
    from xgboost import XGBClassifier
    model=XGBClassifier(objective="multi:softprob",num_class=nclass,n_estimators=180,
                        max_depth=3,learning_rate=.05,min_child_weight=3,
                        subsample=.85,colsample_bytree=.85,reg_lambda=5.,
                        tree_method="hist",n_jobs=4,random_state=seed,
                        early_stopping_rounds=18,eval_metric="mlogloss")
    model.fit(x,y,sample_weight=weights[y],eval_set=[(vx,vy)],
              sample_weight_eval_set=[weights[vy]],verbose=False)
    return BoostClassifier(model)
