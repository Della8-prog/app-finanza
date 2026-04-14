import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge

st.set_page_config(page_title="ETF PRO", layout="centered")
st.title("🚀 Assistente ETF - Versione PRO")
st.write("Analizza i migliori ETF per ogni categoria e crea una classifica con dettagli completi.")

# --- SEZIONE COME FUNZIONA ---
with st.expander("ℹ️ Come funziona questa analisi? (leggi prima di usare)"):
    st.markdown("""
**Cosa analizza il modello?**

Questo strumento scarica i dati reali di borsa degli ultimi 12 mesi per ogni ETF e applica un modello matematico chiamato **Bayesian Ridge** per stimare la direzione del prezzo nel breve termine.

---

**Su cosa si basa?**

Il modello analizza per ogni ETF:
- 📊 I rendimenti giornalieri degli ultimi 4 giorni
- 📈 La media mobile a 5 giorni (trend di breve periodo)
- 📉 La media mobile a 20 giorni (trend di medio periodo)

Combinando questi dati, il modello stima se il prezzo tende a salire o scendere nei prossimi giorni.

---

**Cosa significa ogni segnale?**

🟢 **Segnale positivo** — Il modello prevede una tendenza al rialzo nel breve termine. L'ETF ha mostrato momentum positivo negli ultimi giorni.

🟡 **Segnale debole** — Il modello prevede una leggera tendenza positiva ma con poca forza. Il mercato è incerto o in laterale.

🔴 **Segnale negativo** — Il modello prevede una tendenza al ribasso nel breve termine. L'ETF ha mostrato momentum negativo negli ultimi giorni.

---

**Cosa NON fa questo strumento:**

- ❌ Non prevede il futuro con certezza
- ❌ Non considera notizie, eventi geopolitici o dati macroeconomici
- ❌ Non è una consulenza finanziaria

**Il segnale è utile per capire la tendenza recente, non per decidere da solo se comprare o vendere.**

---

⚠️ *Investi sempre con consapevolezza e consulta un professionista per decisioni importanti.*
    """)

# Un solo ETF per categoria - il più popolare e liquido con ISIN preciso
etf_dict = {
    "S&P 500 — iShares Core S&P 500 UCITS ETF\nISIN: IE00B5BMR087 | Borsa: Milano (MTA)": "CSPX.L",
    "Nasdaq 100 — Invesco EQQQ Nasdaq-100 UCITS ETF\nISIN: IE0032077012 | Borsa: Milano (MTA)": "EQQQ.L",
    "MSCI World — iShares Core MSCI World UCITS ETF\nISIN: IE00B4L5Y983 | Borsa: Milano (MTA)": "IWDA.AS",
    "MSCI All World — Vanguard FTSE All-World UCITS ETF\nISIN: IE00B3RBWM25 | Borsa: Milano (MTA)": "VWCE.DE",
    "Europa — iShares Core MSCI Europe UCITS ETF\nISIN: IE00B4K48X80 | Borsa: Milano (MTA)": "IMEU.AS",
    "Germania DAX — iShares Core DAX UCITS ETF\nISIN: DE0005933931 | Borsa: Francoforte (XETRA)": "EXS1.DE",
    "Italia FTSE MIB — Lyxor FTSE MIB UCITS ETF\nISIN: FR0010010827 | Borsa: Milano (MTA)": "EWI.MI",
    "Mercati Emergenti — iShares Core MSCI EM IMI UCITS ETF\nISIN: IE00BKM4GZ66 | Borsa: Milano (MTA)": "EIMI.AS",
    "Cina — iShares MSCI China UCITS ETF\nISIN: IE00BJ38CT90 | Borsa: Milano (MTA)": "CNEW.AS",
    "India — iShares MSCI India UCITS ETF\nISIN: IE00BZCQB185 | Borsa: Londra (LSE)": "NDIA.L",
    "Giappone — iShares Core MSCI Japan IMI UCITS ETF\nISIN: IE00B4L5YX21 | Borsa: Milano (MTA)": "IJPA.AS",
    "Small Cap USA — iShares MSCI USA Small Cap UCITS ETF\nISIN: IE00B3VWM098 | Borsa: Milano (MTA)": "IUSS.AS",
    "Dividendi — Vanguard FTSE All-World High Dividend UCITS ETF\nISIN: IE00B8GKDB10 | Borsa: Milano (MTA)": "VHYL.AS",
    "Oro — iShares Physical Gold ETC\nISIN: IE00B4ND3602 | Borsa: Milano (MTA)": "IGLN.AS",
    "Obbligazioni — iShares Core Global Aggregate Bond UCITS ETF\nISIN: IE00B3F81409 | Borsa: Milano (MTA)": "AGGG.AS",
    "Immobiliare — iShares Developed Markets Property Yield UCITS ETF\nISIN: IE00B1FZS350 | Borsa: Milano (MTA)": "IWDP.AS",
    "Energia Pulita — iShares Global Clean Energy UCITS ETF\nISIN: IE00B1XNHC34 | Borsa: Milano (MTA)": "INRG.AS",
    "Tecnologia — iShares S&P 500 Information Technology Sector UCITS ETF\nISIN: IE00B3WJKG14 | Borsa: Milano (MTA)": "IUIT.L",
}

# ETF più acquistato — dati fissi aggiornati manualmente (fonte: Borsa Italiana / JustETF)
ETF_PIU_ACQUISTATO = {
    "nome": "MSCI World — iShares Core MSCI World UCITS ETF",
    "isin": "IE00B4L5Y983",
    "borsa": "Milano (MTA)",
    "ticker": "IWDA.AS",
    "aum": "~60 miliardi di euro",
    "perche": [
        "✅ È il più diversificato: investe in oltre 1.500 aziende di 23 paesi sviluppati",
        "✅ Costo bassissimo: TER (spese annue) solo 0,20%",
        "✅ Accumulazione automatica: reinveste i dividendi senza tasse immediate",
        "✅ Molto liquido: facile da comprare e vendere su qualsiasi broker italiano",
        "✅ Ideale per chi inizia: un solo ETF copre tutto il mondo sviluppato",
    ]
}

if st.button("📊 ANALIZZA TUTTO E CREA CLASSIFICA"):
    risultati = []
    barra_progresso = st.progress(0)
    totale = len(etf_dict)

    with st.spinner("Analisi in corso..."):
        for i, (nome_completo, ticker) in enumerate(etf_dict.items()):
            try:
                dati_raw = yf.download(ticker, period="1y", progress=False)
                
                if dati_raw.empty or len(dati_raw) < 50:
                    barra_progresso.progress((i + 1) / totale)
                    continue

                dati = dati_raw.copy()
                
                # Gestione per nuove versioni yfinance (MultiIndex)
                if isinstance(dati.columns, pd.MultiIndex):
                    close_col = dati["Close"].squeeze()
                else:
                    close_col = dati["Close"]

                # Rendimento annuo reale
                prezzo_inizio = float(close_col.iloc[0].item() if hasattr(close_col.iloc[0], 'item') else close_col.iloc[0])
                prezzo_fine = float(close_col.iloc[-1].item() if hasattr(close_col.iloc[-1], 'item') else close_col.iloc[-1])
                rendimento_annuo = ((prezzo_fine - prezzo_inizio) / prezzo_inizio) * 100

                # Modello IA per previsione breve termine
                dati["Rendimento"] = close_col.pct_change()
                dati["R1"] = dati["Rendimento"].shift(1)
                dati["R2"] = dati["Rendimento"].shift(2)
                dati["R3"] = dati["Rendimento"].shift(3)
                dati["R4"] = dati["Rendimento"].shift(4)
                dati["Media5"] = close_col.rolling(5).mean()
                dati["Media20"] = close_col.rolling(20).mean()
                
                dati.dropna(inplace=True)

                if len(dati) < 10:
                    barra_progresso.progress((i + 1) / totale)
                    continue

                X = dati[["R1", "R2", "R3", "R4", "Media5", "Media20"]].values
                y = dati["Rendimento"].values
                
                modello = BayesianRidge()
                modello.fit(X[:-1], y[1:])
                previsione = float(modello.predict(X[-1].reshape(1, -1))[0])

                risultati.append({
                    "nome": nome_completo,
                    "ticker": ticker,
                    "rendimento_annuo": rendimento_annuo,
                    "previsione": previsione
                })

            except Exception:
                pass

            barra_progresso.progress((i + 1) / totale)

    if len(risultati) == 0:
        st.error("Errore nel recupero dei dati. Riprova tra qualche secondo.")
    else:
        risultati.sort(key=lambda x: x["previsione"], reverse=True)

        st.divider()
        st.subheader("🏆 CLASSIFICA ETF")
        st.caption("Ordinata per previsione breve termine del modello IA")

        for r in risultati:
            nome_lines = r["nome"].split("\n")
            titolo = nome_lines[0]
            dettagli = nome_lines[1] if len(nome_lines) > 1 else ""

            rend = r["rendimento_annuo"]
            prev = r["previsione"]

            if prev > 0.002:
                segnale = "🟢 Segnale positivo"
                fn = st.success
            elif prev > 0:
                segnale = "🟡 Segnale debole"
                fn = st.warning
            else:
                segnale = "🔴 Segnale negativo"
                fn = st.error

            fn(f"""**{titolo}**\n
{dettagli}\n
📈 Rendimento ultimo anno: **{rend:+.1f}%**\n
🤖 {segnale}""")

        # --- SEZIONE ETF PIÙ ACQUISTATO ---
        st.divider()
        st.subheader("🏅 ETF più acquistato del momento")

        e = ETF_PIU_ACQUISTATO
        st.info(f"""**{e['nome']}**\n
ISIN: {e['isin']} | Borsa: {e['borsa']}\n
💰 Patrimonio gestito: {e['aum']}""")

        st.markdown("**Perché è il più acquistato?**")
        for motivo in e["perche"]:
            st.markdown(f"- {motivo}")

        st.divider()
        st.caption("⚠️ Questo strumento è solo informativo e non costituisce consulenza finanziaria. Investi sempre con consapevolezza.")
