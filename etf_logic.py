"""Logica di analisi ETF, separata dall'interfaccia Streamlit.

Il modello stima il rendimento del giorno successivo usando solo
informazioni note alla chiusura del giorno corrente. Le feature sono
tutte rapporti o rendimenti, mai livelli di prezzo assoluti, così ETF
con prezzi molto diversi restano confrontabili.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import BayesianRidge

FEATURE_COLUMNS = [
    "return_t",
    "return_t_1",
    "return_t_2",
    "return_t_3",
    "close_vs_ma5",
    "close_vs_ma20",
    "volatility_20",
]

MIN_OBSERVATIONS = 60


def build_feature_frame(close: pd.Series) -> pd.DataFrame:
    """Costruisce feature e target allineati nel tempo.

    Ogni riga ``t`` contiene informazioni note alla chiusura di ``t`` e
    come target il rendimento realizzato in ``t + 1``. L'ultima riga ha
    target ``NaN`` perché il rendimento di domani non è ancora noto: è
    la riga da usare per la previsione corrente.
    """
    close = pd.to_numeric(close, errors="coerce").dropna()
    returns = close.pct_change()

    frame = pd.DataFrame(index=close.index)
    frame["return_t"] = returns
    frame["return_t_1"] = returns.shift(1)
    frame["return_t_2"] = returns.shift(2)
    frame["return_t_3"] = returns.shift(3)
    frame["close_vs_ma5"] = close / close.rolling(5).mean() - 1
    frame["close_vs_ma20"] = close / close.rolling(20).mean() - 1
    frame["volatility_20"] = returns.rolling(20).std()
    frame["target"] = returns.shift(-1)
    return frame.dropna(subset=FEATURE_COLUMNS)


def annual_return(close: pd.Series) -> float:
    """Rendimento percentuale tra la prima e l'ultima chiusura."""
    close = pd.to_numeric(close, errors="coerce").dropna()
    if len(close) < 2 or close.iloc[0] == 0:
        raise ValueError("Servono almeno due prezzi validi")
    return float((close.iloc[-1] / close.iloc[0] - 1) * 100)


def signal_label(prediction: float) -> str:
    if prediction > 0.002:
        return "🟢 Segnale positivo"
    if prediction > 0:
        return "🟡 Segnale debole"
    return "🔴 Segnale negativo"


def _directional_accuracy(actual: pd.Series, predicted) -> float:
    return float(((actual > 0) == (predicted > 0)).mean())


def analyze_close(close: pd.Series) -> dict:
    """Previsione corrente più backtest fuori campione.

    Il backtest addestra il modello sul primo 70% dei dati e lo valuta
    sul restante 30%, mai visto in addestramento. Riporta anche
    l'accuratezza di un riferimento banale (prevedere sempre il segno
    più frequente nel periodo di test), così si capisce se il modello
    aggiunge qualcosa.
    """
    frame = build_feature_frame(close)
    trainable = frame.dropna(subset=["target"])
    if len(trainable) < MIN_OBSERVATIONS:
        raise ValueError(
            f"Dati insufficienti: {len(trainable)} osservazioni utili, "
            f"ne servono almeno {MIN_OBSERVATIONS}"
        )

    split = int(len(trainable) * 0.7)
    train, test = trainable.iloc[:split], trainable.iloc[split:]

    backtest_model = BayesianRidge()
    backtest_model.fit(train[FEATURE_COLUMNS], train["target"])
    test_predictions = backtest_model.predict(test[FEATURE_COLUMNS])
    accuracy = _directional_accuracy(test["target"], test_predictions)
    baseline = max(float((test["target"] > 0).mean()), float((test["target"] <= 0).mean()))

    final_model = BayesianRidge()
    final_model.fit(trainable[FEATURE_COLUMNS], trainable["target"])
    latest_features = frame[FEATURE_COLUMNS].iloc[[-1]]
    prediction = float(final_model.predict(latest_features)[0])

    return {
        "prediction": prediction,
        "signal": signal_label(prediction),
        "annual_return": annual_return(close),
        "backtest_accuracy": accuracy,
        "baseline_accuracy": baseline,
        "backtest_days": len(test),
        "observations": len(trainable),
    }
