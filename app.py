import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge
import plotly.graph_objects as go

st.set_page_config(page_title="Analisi ETF", layout="wide")
st.title("📈 Assistente Strategico ETF")

# Lista dei principali ETF mondiali
etf_dict = {
    "S&P 500 (Mercato USA)": "SPY",
    "Nasdaq 100 (Tecnologia)": "QQQ",
    "Oro (Bene Rifugio)": "GLD",
    "Mercati Emergenti": "EEM",
    "Obbligazionario Governativo": "TLT",
    "Dax (Germania)": "DAX"
}

scelta = st.selectbox("Seleziona l'ETF da analizzare:", list(etf_dict.keys()))
ticker = etf_dict[scelta]

if st.button(f"Analizza {scelta}"):
    dati = yf.download(ticker, period="1y")
    
    # Grafico Professionale
    fig = go.Figure(data=[go.Candlestick(x=dati.index,
                open=dati['Open'], high=dati['High'],
                low=dati['Low'], close=dati['Close'], name='Prezzo ETF')])
    fig.update_layout(title=f"Andamento Storico {scelta}", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    # Analisi Matematica (Bayesian Ridge)
    dati["Rendimento"] = dati["Close"].pct_change()
    dati["R1"] = dati["Rendimento"].shift(1)
    dati["R2"] = dati["Rendimento"].shift(2)
    dati = dati.dropna()

    X = dati[["R1","R2"]].values
    y = dati["Rendimento"].values

    modello = BayesianRidge()
    modello.fit(X[:-1], y[1:])
    previsione = modello.predict(X[-1].reshape(1,-1))[0]

    st.subheader("🎯 Valutazione Algoritmica:")
    if previsione > 0:
        st.success(f"PROBABILE MOMENTUM POSITIVO: Il trend attuale suggerisce forza per {scelta}.")
    else:
        st.warning(f"ATTENDERE: L'algoritmo non rileva segnali di crescita immediata per {scelta}.")
