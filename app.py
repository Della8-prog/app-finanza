import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge

st.set_page_config(page_title="ETF PRO", layout="centered")
st.title("🚀 Assistente ETF - Versione PRO")

st.write("Analizza automaticamente i migliori ETF e crea una classifica.")

# Lista ETF PRO
etf_dict = {
    "S&P 500": "SPY",
    "Nasdaq 100": "QQQ",
    "MSCI World": "IWDA.AS",
    "All Country World": "VWCE.DE",
    "Europa": "VGK",
    "Germania DAX": "EXS1.DE",
    "Italia FTSE MIB": "EWI",
    "Emergenti": "EEM",
    "Cina": "MCHI",
    "India": "INDA",
    "Giappone": "EWJ",
    "Small Cap USA": "IWM",
    "Dividend": "VYM",
    "Growth": "VUG",
    "Value": "VTV",
    "Oro": "GLD",
    "Argento": "SLV",
    "Obbligazioni": "AGG",
    "Bond Lunghi": "TLT",
    "Immobiliare": "VNQ"
}

if st.button("📊 ANALIZZA TUTTO E CREA CLASSIFICA"):
    risultati = []
    barra_progresso = st.progress(0)
    totale = len(etf_dict)

    with st.spinner("Calcolo IA su tutti gli ETF in corso (potrebbe volerci un minuto)..."):
        for i, (nome, ticker) in enumerate(etf_dict.items()):
            try:
                dati = yf.download(ticker, period="1y", progress=False)

                if dati.empty or len(dati) < 50:
                    continue

                dati["Rendimento"] = dati["Close"].pct_change()
                dati["R1"] = dati["Rendimento"].shift(1)
                dati["R2"] = dati["Rendimento"].shift(2)
                dati["R3"] = dati["Rendimento"].shift(3)
                dati["R4"] = dati["Rendimento"].shift(4)
                dati["Media5"] = dati["Close"].rolling(5).mean()
                dati["Media20"] = dati["Close"].rolling(20).mean()

                dati = dati.dropna()
                
                if len(dati) < 10:
                    continue

                X = dati[["R1","R2","R3","R4","Media5","Media20"]].values
                y = dati["Rendimento"].values

                modello = BayesianRidge()
                modello.fit(X[:-1], y[1:])

                previsione = modello.predict(X[-1].reshape(1,-1))[0]
                
                if isinstance(previsione, pd.Series):
                    previsione = previsione.iloc[0]

                risultati.append((nome, ticker, float(previsione)))

            except Exception:
                pass
            
            # Aggiornamento barra di caricamento visiva
            barra_progresso.progress((i + 1) / totale)

    if len(risultati) == 0:
        st.error("Errore nel recupero dei dati dai server.")
    else:
        # Ordina la classifica dal valore più alto al più basso
        risultati.sort(key=lambda x: x[2], reverse=True)

        st.divider()
        st.subheader("🏆 CLASSIFICA ETF")

        for nome, ticker, score in risultati:
            if score > 0.002:
                st.success(f"🟢 **{nome}** ({ticker}) → Forte positivo")
            elif score > 0:
                st.warning(f"🟡 **{nome}** ({ticker}) → Debole positivo")
            else:
                st.error(f"🔴 **{nome}** ({ticker}) → Negativo")

        st.caption("Classifica basata sul modello matematico e dati dell'ultimo anno.")
