import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge

st.set_page_config(page_title="ETF Assistant", layout="centered")
st.title("📊 ETF Assistant (Versione Definitiva)")

etf_dict = {
"S&P 500": "SPY",
"Nasdaq 100": "QQQ",
"MSCI World": "IWDA.AS",
"Emerging Markets": "EEM",
"Europa": "VGK",
"DAX": "EXS1.DE",
"Italia": "EWI",
"Giappone": "EWJ",
"India": "INDA",
"Cina": "MCHI",
"Oro": "GLD",
"Argento": "SLV",
"Obbligazioni USA": "AGG",
"Bond Lunghi": "TLT",
"Immobiliare": "VNQ"
}

scelta = st.selectbox("Scegli ETF", list(etf_dict.keys()))
ticker = etf_dict[scelta]

if st.button("📊 Analizza"):
try:
dati = yf.download(ticker, period="1y", progress=False)

```
    if dati.empty:
        st.error("Dati non disponibili per questo ETF")
    else:
        dati["R"] = dati["Close"].pct_change()

        dati["R1"] = dati["R"].shift(1)
        dati["R2"] = dati["R"].shift(2)
        dati["R3"] = dati["R"].shift(3)

        dati = dati.dropna()

        if len(dati) < 50:
            st.error("Troppi pochi dati per analisi affidabile")
        else:
            X = dati[["R1","R2","R3"]].values
            y = dati["R"].values

            model = BayesianRidge()
            model.fit(X[:-1], y[1:])

            pred = model.predict(X[-1].reshape(1,-1))[0]

            st.divider()
            st.write(f"ETF selezionato: **{scelta} ({ticker})**")

            if pred > 0.002:
                st.success("🟢 SEGNALE POSITIVO")
            elif pred > 0:
                st.warning("🟡 SEGNALE DEBOLE")
            else:
                st.error("🔴 SEGNALE NEGATIVO")

            st.caption("Analisi statistica su dati storici. Non è consulenza finanziaria.")

except Exception as e:
    st.error("Errore nel caricamento dati")
```
