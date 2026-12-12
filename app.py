import pandas as pd
import streamlit as st
import yfinance as yf

from etf_logic import analyze_close

st.set_page_config(page_title="ETF PRO", layout="centered")
st.title("🚀 Assistente ETF - Versione PRO")
st.write("Analizza i migliori ETF per ogni categoria e crea una classifica con dettagli completi.")

with st.expander("ℹ️ Come funziona questa analisi? (leggi prima di usare)"):
    st.markdown("""
**Cosa analizza il modello?**

Questo strumento scarica i dati reali di borsa degli ultimi 12 mesi per ogni ETF
e applica un modello matematico chiamato **Bayesian Ridge** per stimare la
direzione del prezzo nel breve termine.

**Su cosa si basa?** Rendimenti degli ultimi giorni, distanza del prezzo dalle
medie mobili a 5 e 20 giorni e volatilità recente. Sono tutte grandezze
relative, confrontabili tra ETF con prezzi diversi.

**Quanto è affidabile?** Per ogni ETF mostriamo anche un **backtest**: il
modello viene addestrato sul primo 70% dei dati e valutato sul restante 30%,
mai visto prima. Se la sua accuratezza non supera quella del riferimento
banale mostrato accanto, il segnale va considerato debole.

**Cosa NON fa:** non prevede il futuro con certezza, non considera notizie o
dati macroeconomici e **non è una consulenza finanziaria**.

⚠️ *Investi sempre con consapevolezza e consulta un professionista per decisioni importanti.*
    """)

# Un solo ETF per categoria - il più popolare e liquido con ISIN preciso.
# I ticker sono quelli Yahoo Finance: per alcuni ETF la quotazione usata per i
# dati è Londra/Francoforte anche se l'ISIN è quotato anche a Milano.
etf_dict = {
    "S&P 500 — iShares Core S&P 500 UCITS ETF\nISIN: IE00B5BMR087 | Borsa: Milano (MTA)": "CSPX.L",
    "Nasdaq 100 — Invesco EQQQ Nasdaq-100 UCITS ETF\nISIN: IE0032077012 | Borsa: Milano (MTA)": "EQQQ.L",
    "MSCI World — iShares Core MSCI World UCITS ETF\nISIN: IE00B4L5Y983 | Borsa: Milano (MTA)": "IWDA.AS",
    "MSCI All World — Vanguard FTSE All-World UCITS ETF\nISIN: IE00B3RBWM25 | Borsa: Milano (MTA)": "VWCE.DE",
    "Europa — iShares Core MSCI Europe UCITS ETF\nISIN: IE00B4K48X80 | Borsa: Milano (MTA)": "IMEU.AS",
    "Germania DAX — iShares Core DAX UCITS ETF\nISIN: DE0005933931 | Borsa: Francoforte (XETRA)": "EXS1.DE",
    "Italia FTSE MIB — Lyxor FTSE MIB UCITS ETF\nISIN: FR0010010827 | Borsa: Milano (MTA)": "ETFMIB.MI",
    "Mercati Emergenti — iShares Core MSCI EM IMI UCITS ETF\nISIN: IE00BKM4GZ66 | Borsa: Milano (MTA)": "EIMI.L",
    "Cina — iShares MSCI China UCITS ETF\nISIN: IE00BJ38CT90 | Borsa: Milano (MTA)": "CNEW.L",
    "India — iShares MSCI India UCITS ETF\nISIN: IE00BZCQB185 | Borsa: Londra (LSE)": "NDIA.L",
    "Giappone — iShares Core MSCI Japan IMI UCITS ETF\nISIN: IE00B4L5YX21 | Borsa: Milano (MTA)": "IJPA.AS",
    "Small Cap USA — iShares MSCI USA Small Cap UCITS ETF\nISIN: IE00B3VWM098 | Borsa: Milano (MTA)": "CSUSS.MI",
    "Dividendi — Vanguard FTSE All-World High Dividend UCITS ETF\nISIN: IE00B8GKDB10 | Borsa: Milano (MTA)": "VHYL.AS",
    "Oro — iShares Physical Gold ETC\nISIN: IE00B4ND3602 | Borsa: Milano (MTA)": "IGLN.L",
    "Obbligazioni — iShares Core Global Aggregate Bond UCITS ETF\nISIN: IE00B3F81409 | Borsa: Milano (MTA)": "AGGG.L",
    "Immobiliare — iShares Developed Markets Property Yield UCITS ETF\nISIN: IE00B1FZS350 | Borsa: Milano (MTA)": "IWDP.AS",
    "Energia Pulita — iShares Global Clean Energy UCITS ETF\nISIN: IE00B1XNHC34 | Borsa: Milano (MTA)": "INRG.L",
    "Tecnologia — iShares S&P 500 Information Technology Sector UCITS ETF\nISIN: IE00B3WJKG14 | Borsa: Milano (MTA)": "IUIT.L",
}

# ETF in evidenza: dati inseriti manualmente, da verificare periodicamente
# (fonte: Borsa Italiana / JustETF). Non è una classifica di vendite in tempo reale.
ETF_IN_EVIDENZA = {
    "nome": "MSCI World — iShares Core MSCI World UCITS ETF",
    "isin": "IE00B4L5Y983",
    "borsa": "Milano (MTA)",
    "aum": "~60 miliardi di euro (dato manuale, da verificare)",
    "perche": [
        "✅ È il più diversificato: investe in oltre 1.500 aziende di 23 paesi sviluppati",
        "✅ Costo bassissimo: TER (spese annue) solo 0,20%",
        "✅ Accumulazione automatica: reinveste i dividendi senza tasse immediate",
        "✅ Molto liquido: facile da comprare e vendere su qualsiasi broker italiano",
        "✅ Ideale per chi inizia: un solo ETF copre tutto il mondo sviluppato",
    ],
}


@st.cache_data(ttl=3600, show_spinner=False)
def download_close(ticker: str) -> pd.Series:
    """Scarica un anno di chiusure; i risultati restano in cache un'ora."""
    data = yf.download(ticker, period="1y", progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError("nessun dato restituito da Yahoo Finance")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):  # nuove versioni yfinance: MultiIndex
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna()
    if len(close) < 60:
        raise ValueError(f"solo {len(close)} chiusure valide")
    return close


def analyze_all() -> tuple[list[dict], list[str]]:
    results, failures = [], []
    progress = st.progress(0)
    for i, (name, ticker) in enumerate(etf_dict.items()):
        try:
            close = download_close(ticker)
            result = analyze_close(close)
            result.update(name=name, ticker=ticker, last_date=close.index[-1])
            results.append(result)
        except Exception as exc:  # mai nascondere un ETF mancante
            failures.append(f"{ticker}: {exc}")
        progress.progress((i + 1) / len(etf_dict))
    results.sort(key=lambda r: r["prediction"], reverse=True)
    return results, failures


if st.button("📊 ANALIZZA TUTTO E CREA CLASSIFICA"):
    with st.spinner("Analisi in corso..."):
        risultati, fallimenti = analyze_all()

    if fallimenti:
        st.warning(
            "⚠️ Classifica incompleta, questi ETF non sono stati analizzati:\n"
            + "\n".join(f"- {f}" for f in fallimenti)
        )

    if not risultati:
        st.error("Errore nel recupero dei dati. Riprova tra qualche secondo.")
    else:
        st.divider()
        st.subheader("🏆 CLASSIFICA ETF")
        st.caption(
            "Ordinata per previsione di breve termine. Dati aggiornati al "
            f"{max(r['last_date'] for r in risultati):%d/%m/%Y}."
        )

        for r in risultati:
            titolo, _, dettagli = r["name"].partition("\n")
            if r["prediction"] > 0.002:
                fn = st.success
            elif r["prediction"] > 0:
                fn = st.warning
            else:
                fn = st.error
            fn(
                f"**{titolo}**\n\n{dettagli}\n\n"
                f"📈 Rendimento ultimo anno: **{r['annual_return']:+.1f}%**\n\n"
                f"🤖 {r['signal']}\n\n"
                f"🧪 Backtest ({r['backtest_days']} giorni mai visti dal modello): "
                f"direzione giusta nel **{r['backtest_accuracy']:.0%}** dei casi, "
                f"contro {r['baseline_accuracy']:.0%} del riferimento banale"
            )

        st.divider()
        st.subheader("🏅 ETF in evidenza")
        e = ETF_IN_EVIDENZA
        st.info(
            f"**{e['nome']}**\n\nISIN: {e['isin']} | Borsa: {e['borsa']}\n\n"
            f"💰 Patrimonio gestito: {e['aum']}"
        )
        st.markdown("**Perché è interessante?**")
        for motivo in e["perche"]:
            st.markdown(f"- {motivo}")

        st.divider()
        st.caption("⚠️ Questo strumento è solo informativo e non costituisce consulenza finanziaria. Investi sempre con consapevolezza.")
