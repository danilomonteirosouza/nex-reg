import numpy as np
from sklearn.ensemble import RandomForestRegressor
from nexreg.models.registry import model_fingerprint, file_fingerprint, save_model, load_model


def test_fingerprint_includes_fitted_state():
    X=np.arange(60,dtype=float).reshape(20,3)
    a=RandomForestRegressor(n_estimators=3,random_state=0).fit(X,np.arange(20))
    b=RandomForestRegressor(n_estimators=3,random_state=0).fit(X,np.arange(20)[::-1])
    assert model_fingerprint(a)!=model_fingerprint(b)


def test_persisted_model_fingerprint_is_stable_across_prediction_calls(tmp_path):
    X=np.arange(60,dtype=float).reshape(20,3); y=np.arange(20,dtype=float)
    model=RandomForestRegressor(n_estimators=3,random_state=0).fit(X,y)
    path=tmp_path/'model.joblib'; save_model(model,path)
    h1=file_fingerprint(path)
    loaded=load_model(path); loaded.predict(X[:5]); loaded.predict(X[-5:])
    h2=file_fingerprint(path)
    assert h1==h2
