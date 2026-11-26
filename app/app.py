import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import joblib, numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
from common import RAW, add_features
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="Wine Quality - Hackathon", layout="wide")
st.title("Wine Quality: Calidad Superior vs Estándar")

@st.cache_data
def load():
    return pd.read_csv(ROOT/"data"/"train_public.csv"), pd.read_csv(ROOT/"entregas"/"resultados_cv.csv")
@st.cache_resource
def model(): return joblib.load(ROOT/"app"/"modelo_final.joblib")
tr, res = load(); art = model()

t1, t2, t3 = st.tabs(["EDA / PCA", "Comparativa de modelos", "Simulador"])
with t1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Correlación con target")
        corr = tr[RAW+["target"]].corr()["target"].drop("target").sort_values()
        fig, ax = plt.subplots(); corr.plot.barh(ax=ax); st.pyplot(fig)
    with c2:
        st.subheader("PCA 2D (variables escaladas + features nuevas)")
        Z = StandardScaler().fit_transform(add_features(tr)); P = PCA(2).fit(Z)
        Q = P.transform(Z); fig, ax = plt.subplots()
        ax.scatter(Q[:,0], Q[:,1], c=tr.target, s=6, cmap="coolwarm", alpha=.5)
        ax.set_xlabel(f"PC1 ({P.explained_variance_ratio_[0]:.0%})"); ax.set_ylabel(f"PC2 ({P.explained_variance_ratio_[1]:.0%})")
        st.pyplot(fig)
with t2:
    st.subheader("F1-Macro en validación cruzada estratificada (5 folds)")
    st.dataframe(res, width='stretch')
    st.caption("F1_umbral_anidado = estimación honesta con el umbral elegido fuera del fold evaluado.")
with t3:
    st.subheader("Simulador interactivo")
    cols = st.columns(4); vals = {}
    for i, c in enumerate(RAW):
        lo, hi, med = float(tr[c].min()), float(tr[c].max()), float(tr[c].median())
        vals[c] = cols[i % 4].slider(c, lo, hi, med, step=(hi-lo)/200)
    x = pd.DataFrame([vals]); p = art["model"].predict_proba(x)[0, 1]; thr = art["threshold"]
    st.metric("Probabilidad (SVM-RBF)", f"{p:.3f}", help=f"Umbral de decisión: {thr:.3f}")
    st.success("Calidad Superior (1)") if p >= thr else st.info("Calidad Estándar (0)")