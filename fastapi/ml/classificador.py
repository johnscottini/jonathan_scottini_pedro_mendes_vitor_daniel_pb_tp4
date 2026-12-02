"""Carrega o classificador de intenção treinado e faz a previsão.

O modelo (`modelo_intent.joblib`) é um `Pipeline` CountVectorizer + Regressão Logística
serializado por `treino.py`. É carregado uma única vez, na primeira chamada
(lazy load), e reaproveitado — carregar do disco é a parte lenta, então não se
repete a cada requisição.

É este módulo que o `POST /classify` usa. Substitui a lógica simulada de
`core/intencao.py` (que fica só como fallback caso o modelo não esteja presente).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import joblib

MODELO_PATH = Path(__file__).resolve().parent / "modelo_intent.joblib"


@lru_cache(maxsize=1)
def _carregar_modelo():
    """Carrega o pipeline do disco uma vez. Levanta erro claro se faltar o arquivo."""
    if not MODELO_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODELO_PATH}. "
            "Rode `python fastapi/ml/treino.py` para gerá-lo."
        )
    return joblib.load(MODELO_PATH)


def modelo_disponivel() -> bool:
    return MODELO_PATH.exists()


def classificar(texto: str) -> Tuple[str, float]:
    """Devolve `(intenção, probabilidade)` para a mensagem do cliente."""
    modelo = _carregar_modelo()
    intent = modelo.predict([texto])[0]
    # Probabilidade da classe prevista (o máximo do vetor de `predict_proba`).
    probabilidade = float(modelo.predict_proba([texto]).max())
    return intent, probabilidade
