import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge

st.title("Assistente Finanziario")

if st.button("Analizza Bitcoin"):
    dati = yf.download("BTC-USD", period="1y")

    dati["Rendimento"] = dati["Close"].pct_change()
    dati["R1"] = dati["Rendimento"].shift(1)
    dati["R2"] = dati["Rendimento"].shift(2)
    dati["R3"] = dati["Rendimento"].shift(3)

    dati = dati.dropna()

    X = dati[["R1","R2","R3"]].values
    y = dati["Rendimento"].values

    modello = BayesianRidge()
    modello.fit(X[:-1], y[1:])

    previsione = modello.predict(X[-1].reshape(1,-1))[0]

    if previsione > 0:
        st.success("COMPRA")
    else:
        st.error("NON FARE NULLA")
