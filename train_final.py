import pandas as pd, numpy as np, time, json, warnings, joblib, pathlib
warnings.filterwarnings('ignore')
from common import *
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier   # solo agrega probabilidades de SVM+MLP (no arboles)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score

ROOT = pathlib.Path(__file__).resolve().parent
tr=pd.read_csv(ROOT/'data'/'train_public.csv')
te=pd.read_csv(ROOT/'data'/'test_public_features.csv')
y=tr.target.values
FE=lambda: FunctionTransformer(add_features)
RAWT=lambda: FunctionTransformer(lambda X:X[RAW])
cv=StratifiedKFold(5,shuffle=True,random_state=42)

def thr_search(y,p):
    ts=np.linspace(0.15,0.7,111); f=[f1_score(y,(p>=t).astype(int),average='macro') for t in ts]
    i=int(np.argmax(f)); return ts[i], f[i]

models = {
 'kNN baseline (raw, k=3, manhattan)': Pipeline([('r',RAWT()),('s',StandardScaler()),('m',KNeighborsClassifier(3,metric='manhattan'))]),
 'kNN + FE (k=5, manhattan)':          Pipeline([('f',FE()),('s',StandardScaler()),('m',KNeighborsClassifier(5,metric='manhattan'))]),
 'PCA95 + SVM-RBF (FE)':               Pipeline([('f',FE()),('s',StandardScaler()),('p',PCA(0.95)),('m',SVC(C=3,gamma=0.06,probability=True,random_state=0))]),
 'SVM-RBF (FE, C=3, g=0.06)':          Pipeline([('f',FE()),('s',StandardScaler()),('m',SVC(C=3,gamma=0.06,probability=True,random_state=0))]),
 'MLP (FE, 128 relu, a=0.1)':          Pipeline([('f',FE()),('s',StandardScaler()),('m',MLPClassifier((128,),alpha=0.1,max_iter=800,early_stopping=True,random_state=0))]),
}
def ensemble():
    est=[('svm1',SVC(C=3,gamma=0.06,probability=True,random_state=0)),
         ('svm2',SVC(C=30,gamma=0.03,probability=True,random_state=1))]
    est+=[(f'mlp{s}',MLPClassifier((128,),alpha=0.1,max_iter=800,early_stopping=True,random_state=s)) for s in range(4)]
    return Pipeline([('f',FE()),('s',StandardScaler()),('m',VotingClassifier(est,voting='soft'))])
models['Ensamble SVM x2 + MLP x4 (FE)']=ensemble()

rows=[]; oof={}
for name,m in models.items():
    t=time.time(); p=cross_val_predict(m,tr,y,cv=cv,method='predict_proba',n_jobs=-1)[:,1]; dt=time.time()-t
    f05=f1_score(y,(p>=0.5).astype(int),average='macro'); thr,ft=thr_search(y,p)
    # estimacion anidada del umbral: umbral elegido en 4 folds, aplicado al 5to
    pred=np.zeros(len(y),int)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=1).split(tr,y):
        t_,_=thr_search(y[a],p[a]); pred[b]=(p[b]>=t_)
    fn=f1_score(y,pred,average='macro')
    rows.append(dict(modelo=name,f1_macro_thr05=round(f05,4),f1_macro_thr_opt=round(ft,4),f1_macro_umbral_anidado=round(fn,4),umbral=round(thr,3),tiempo_cv_s=round(dt,1)))
    oof[name]=p; print(rows[-1],flush=True)
ENTREGAS = ROOT/'entregas'
ENTREGAS.mkdir(exist_ok=True)
res=pd.DataFrame(rows); res.to_csv(ENTREGAS/'resultados_cv.csv',index=False)

best='SVM-RBF (FE, C=3, g=0.06)'
thr,_=thr_search(y,oof[best]); print('umbral final',thr)
final=models[best].fit(tr,y)
MODEL_DIR = ROOT/'app'
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump({'model':final,'threshold':float(thr)},MODEL_DIR/'modelo_final.joblib')
pt=final.predict_proba(te)[:,1]
sub=pd.DataFrame({'id':te.id,'prediction':(pt>=thr).astype(int)})
sub.to_csv(ENTREGAS/'submission.csv',index=False)
print(sub.shape,sub.prediction.mean(),sub.isna().sum().sum(),(sub.id==te.id).all())
json.dump({'umbral':float(thr)},open(ROOT/'umbral.json','w'))
