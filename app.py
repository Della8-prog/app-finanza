import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge
import plotly.graph_objects as go

st.set_page_config(page_title="Analisi ETF Professionale", layout="wide")
st.title("📈 Analizzatore Strategico ETF")

# Sidebar per la scelta
st.sidebar.header("Impostazioni")
tipo_ricerca = st.sidebar.radio("Scegli modalità:", ["Lista Predefinita", "Ricerca Libera Ticker"])

etf_dict = {
    "S&P 500 (USA)": "SPY",
    "Nasdaq 100 (Tecnologia)": "QQQ",
    "Oro": "GLD",
    "Mercati Emergenti": "EEM",
    "Obbligazioni 20+Y": "TLT",
    "Dax 40 (Germania)": "DAX"
}

if tipo_ricerca == "Lista Predefinita":
    scelta = st.selectbox("Seleziona ETF:", list(etf_dict.keys()))
    ticker = etf_dict[scelta]
else:
    ticker = st.text_input("Inserisci Ticker (es: VUSA.L, IWDA.AS, TSLA):", "VUSA.L").upper()

if st.button(f"Analizza {ticker}"):
    with st.spinner('Scaricando dati...'):
        dati = yf.download(ticker, period="1y")
    
    if dati.empty:
        st.error("Ticker non trovato. Verifica il simbolo su Yahoo Finance.")
    else:
        # Grafico
        fig = go.Figure(data=[go.Candlestick(x=dati.index,
                    open=dati['Open'], high=dati['High'],
                    low=dati['Low'], close=dati['Close'], name='Prezzo')])
        fig.update_layout(title=f"Andamento {ticker}", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

        # Calcolo Rendimenti e Previsione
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
            st.success(f"PROBABILE MOMENTUM POSITIVO per {ticker}")
        else:
            st.warning(f"ATTENZIONE: Nessun segnale di forza rilevato per {ticker}")
