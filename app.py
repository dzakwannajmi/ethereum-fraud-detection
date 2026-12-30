"""Streamlit app: flag Ethereum accounts that show signs of fraud.

Files that must sit in the same folder (all of them come from the Kaggle notebook):
model_terbaik.joblib, contoh_data.csv, requirements.txt
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
SUMBER = "https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset"

st.set_page_config(page_title="Ethereum Fraud Detection", page_icon="🔎", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model_terbaik.joblib")


def baca_csv(sumber):
    # read the CSV the same way as the notebook: only empty cells count as missing
    return pd.read_csv(sumber, keep_default_na=False, na_values=[""])


@st.cache_data
def muat_contoh():
    return baca_csv(FOLDER / "contoh_data.csv")


paket = muat_model()
MODEL, FITUR, AMBANG = paket["model"], paket["fitur"], paket["ambang"]
ERC20 = [f for f in FITUR if "ERC20" in f]
ETH = [f for f in FITUR if f not in ERC20]
TOTAL_TX = "total transactions (including tnx to create contract"


def siapkan(data):
    """Validate the data, then fill empty cells with 0 as in the notebook. Spaces around column names are ignored."""
    if data.empty:
        raise ValueError("The file has no data rows.")
    nama = [str(k).strip() for k in data.columns]
    peta = dict(zip(nama, data.columns))
    hilang = [f.strip() for f in FITUR if f.strip() not in peta]
    if hilang:
        raise ValueError("Missing columns: " + ", ".join(hilang))
    ganda = [f.strip() for f in FITUR if nama.count(f.strip()) > 1]
    if ganda:
        raise ValueError("Columns that appear more than once: " + ", ".join(ganda))
    asli = data[[peta[f.strip()] for f in FITUR]].copy()
    asli.columns = FITUR
    X = asli.apply(pd.to_numeric, errors="coerce").astype(float)
    # empty cells are allowed; text and infinite values are rejected instead of silently becoming 0
    kosong = asli.isna() | asli.astype(str).apply(lambda s: s.str.strip() == "")
    salah = ~kosong & ~np.isfinite(X)
    if salah.any().any():
        kolom = [f.strip() for f in FITUR if salah[f].any()]
        baris = salah.any(axis=1).to_numpy().nonzero()[0]
        raise ValueError(f"Non-numeric values in {len(baris)} row(s) (first data row: {baris[0] + 1}), "
                         "columns: " + ", ".join(kolom))
    return X.fillna(paket["isi_kosong"])


def peluang(X):
    return MODEL.predict_proba(X.to_numpy())[:, 1]


def kontribusi(X):
    """SHAP contribution of each feature. Available for LightGBM and XGBoost only."""
    if paket["nama_model"] == "LightGBM":
        v = MODEL.booster_.predict(X.to_numpy(), pred_contrib=True)
    elif paket["nama_model"] == "XGBoost":
        import xgboost as xgb
        v = MODEL.get_booster().predict(xgb.DMatrix(X.to_numpy()), pred_contribs=True)
    else:
        return None
    return pd.Series(np.asarray(v)[0, :-1], index=[f.strip() for f in FITUR])


st.title("Ethereum Account Fraud Detection")
st.write(f"A **{paket['nama_model']}** model estimates whether an account shows signs of fraud, using {len(FITUR)} of its transaction features.")
tab_satu, tab_file, tab_model = st.tabs(["Single account", "CSV file", "About the model"])

with tab_satu:
    contoh = muat_contoh()
    st.write("Pick a sample account from the test data, then edit its values if you like.")
    nomor = st.selectbox("Sample account", contoh.index, format_func=lambda i: contoh.at[i, "Address"])
    awal = siapkan(contoh.loc[[nomor]]).iloc[0]
    with st.form("isian"):
        nilai = {}
        for judul, daftar in [("Ether transactions", ETH), ("ERC20 token transactions", ERC20)]:
            with st.expander(f"{judul} ({len(daftar)} features)"):
                kolom = st.columns(3)
                for i, f in enumerate(daftar):
                    nilai[f] = kolom[i % 3].number_input(f.strip(), value=float(awal[f]), format="%.6g", key=f"{nomor}-{f}")
        kirim = st.form_submit_button("Predict", type="primary")
    if kirim:
        X = pd.DataFrame([nilai])[FITUR]
        p = float(peluang(X)[0])
        kiri, kanan = st.columns([1, 2])
        kiri.metric("Fraud score", f"{p:.1%}")
        if p > AMBANG:
            kiri.error("Flagged as possible fraud")
        else:
            kiri.success("Not flagged")
        kiri.caption(f"Decision threshold: {AMBANG:.0%}. This is a model prediction, not proof of fraud.")
        kiri.write("Dataset label: " + ("**fraud**" if contoh.at[nomor, "FLAG"] == 1 else "**legitimate**") + " (for this account's original values)")
        if X[TOTAL_TX].iloc[0] == 0:
            st.warning("This account has no transactions. In the training data such accounts appear only in the fraud class, "
                       "so the score cannot be used as evidence.")
        k = kontribusi(X)
        if k is not None:
            atas = k[k.abs().nlargest(8).index]
            kanan.write("Features that influence the score the most (positive = towards fraud)")
            grafik = alt.Chart(atas.rename_axis("feature").reset_index(name="contribution")).mark_bar().encode(
                x=alt.X("contribution:Q", title="contribution"),
                y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)))
            kanan.altair_chart(grafik)
            kanan.caption("Contributions are on the log-odds scale, not percentage points of probability.")

with tab_file:
    st.write("Upload a CSV with the same column names as the Kaggle dataset. Empty cells are filled with 0, as during training.")
    st.download_button("Download sample CSV", (FOLDER / "contoh_data.csv").read_bytes(), "contoh_data.csv", "text/csv")
    berkas = st.file_uploader("CSV file", type="csv")
    if berkas is not None:
        try:
            data = baca_csv(berkas)
            p = peluang(siapkan(data))
        except ValueError as e:
            st.error(f"The file could not be processed. {e}")
        else:
            hasil = data[[c for c in ["Address", "FLAG"] if c in data.columns]].rename(columns={"FLAG": "reference_label"})
            hasil["fraud_score"] = p.round(4)
            hasil["prediction"] = np.where(p > AMBANG, "fraud", "legitimate")
            hasil["threshold"] = AMBANG
            a, b = st.columns(2)
            a.metric("Accounts", len(hasil))
            b.metric("Flagged", int((p > AMBANG).sum()))
            st.dataframe(hasil.sort_values("fraud_score", ascending=False), hide_index=True)
            st.download_button("Download results", hasil.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")

with tab_model:
    m = paket["metrik_uji"]
    st.write("Scores on the held-out test set (about 20% of the data, not used to train this model). "
             "Earlier experiments had already seen these rows, so this is not a fully independent test.")
    for kol, (nama, kunci) in zip(st.columns(5), [("PR-AUC", "pr_auc"), ("F1", "f1"), ("Precision", "presisi"),
                                                  ("Recall", "recall"), ("Accuracy", "akurasi")]):
        kol.metric(nama, f"{m[kunci]:.3f}")
    st.subheader("Limitations")
    st.markdown(
        "- This app is for coursework and research. Its output is not proof that an account owner committed fraud.\n"
        "- The model was trained on a single dataset, so results for accounts outside it may differ.\n"
        "- Every account with no transactions in the dataset is labelled fraud, so such accounts tend to get high scores.\n"
        "- Token names are not used, because the way they are written in the dataset leaks the label."
    )
    st.caption(f"Data: [Ethereum Fraud Detection Dataset, V. Aliyev]({SUMBER}), DbCL v1.0 / ODbL licence.")
