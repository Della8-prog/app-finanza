# Assistente ETF — Versione PRO

App Streamlit che analizza 18 ETF UCITS (uno per categoria), scarica un anno
di dati da Yahoo Finance e mostra una classifica basata su un modello
Bayesian Ridge che stima la direzione di breve periodo.

> ⚠️ Strumento solo informativo: non è consulenza finanziaria e il segnale
> non prevede il futuro. Per ogni ETF l'app mostra un backtest fuori campione
> e il confronto con un riferimento banale, per giudicare quanto il modello
> sia affidabile.

## Avvio

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struttura

- `app.py` — interfaccia Streamlit, download dati con cache di un'ora,
  errori di download sempre mostrati (mai ETF saltati in silenzio)
- `etf_logic.py` — feature, modello e backtest, separati dall'interfaccia
- `tests/` — test della logica con dati sintetici

## Test

```bash
python -m unittest discover -s tests
```

## Come funziona il modello

Le feature, note alla chiusura del giorno corrente, sono rendimenti recenti,
distanza del prezzo dalle medie mobili a 5 e 20 giorni e volatilità a 20
giorni: tutte grandezze relative, confrontabili tra ETF diversi. Il target è
il rendimento del giorno successivo. Il backtest addestra sul primo 70% dei
dati e valuta sul restante 30%, mai visto in addestramento.
