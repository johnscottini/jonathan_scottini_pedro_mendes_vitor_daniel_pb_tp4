"""Treino e avaliação do classificador de intenção (TP4).

Pipeline da tarefa 1 do TP4: CountVectorizer + Regressão Logística, com busca de
hiperparâmetros por `GridSearchCV`. Avalia com matriz de confusão, precision,
recall e F1 por classe e ROC-AUC, e compara com uma baseline de classe mais
frequente. Salva o pipeline treinado em `modelo_intent.joblib`.

Rodar da raiz do repositório:

    python fastapi/ml/treino.py

Dataset: `data/bitext_customer_support.csv` (Bitext — o mesmo usado nas aulas).
X = coluna `instruction` (mensagem do cliente); y = coluna `intent` (27 classes).
O dataset do EDA (Customer Support Ticket) tem descrições em template que não
predizem o tipo (F1 macro no nível do acaso), por isso o classificador usa o
dataset de intenções.

O dataset bruto tem duplicatas exatas de texto; `carregar_dados()` remove essas
duplicatas antes do `train_test_split`, para que a mesma mensagem não apareça em
treino e teste ao mesmo tempo (vazamento por duplicata).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR.parent.parent / "data" / "bitext_customer_support.csv"
MODELO_PATH = BASE_DIR / "modelo_intent.joblib"
METRICAS_PATH = BASE_DIR / "metricas.json"

TEXTO = "instruction"
ALVO = "intent"
RANDOM_STATE = 42


def carregar_dados() -> tuple[pd.Series, pd.Series, int, int]:
    """Carrega o CSV e remove duplicatas exatas de texto antes do split.

    Sem isso, a mesma mensagem pode cair em treino e em teste ao mesmo tempo,
    inflando artificialmente a avaliação (vazamento por duplicata). Retorna
    também `n_bruto`/`n_dedup` para registrar o achado em `metricas.json`.
    """
    df = pd.read_csv(DATA_CSV)
    n_bruto = len(df)
    df = df.drop_duplicates(subset=[TEXTO]).reset_index(drop=True)
    n_dedup = len(df)
    print(
        f"Dedup por '{TEXTO}' exata: {n_bruto} -> {n_dedup} linhas "
        f"({n_bruto - n_dedup} duplicatas removidas)."
    )
    X = df[TEXTO].astype(str)
    y = df[ALVO].astype(str)
    return X, y, n_bruto, n_dedup


def construir_busca() -> GridSearchCV:
    """Pipeline CountVectorizer + LogReg e a grade de hiperparâmetros.

    Dois parâmetros, três valores cada (requisito do enunciado):
      - `count__min_df`: descarta termos muito raros (1, 2, 5);
      - `clf__C`: regularização da Regressão Logística (0.1, 1, 10).
    """
    pipeline = Pipeline(
        [
            ("count", CountVectorizer(stop_words="english")),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    grade = {
        "count__min_df": [1, 2, 5],
        "clf__C": [0.1, 1, 10],
    }
    return GridSearchCV(
        pipeline, grade, cv=5, scoring="f1_macro", n_jobs=-1, verbose=1
    )


def avaliar(modelo, X_train, y_train, X_test, y_test, classes) -> dict:
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)

    relatorio = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    matriz = confusion_matrix(y_test, y_pred, labels=classes)
    auc = roc_auc_score(y_test, y_proba, multi_class="ovr", labels=classes)

    # Baseline: prever sempre a classe mais frequente, ajustada com TREINO.
    # (Corrigido: antes ajustava com X_test/y_test, vazamento de dados —
    # a baseline não pode "ver" o conjunto em que depois é avaliada.)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_pred = baseline.predict(X_test)
    baseline_f1 = f1_score(y_test, base_pred, average="macro", zero_division=0)

    return {
        "f1_macro": relatorio["macro avg"]["f1-score"],
        "accuracy": relatorio["accuracy"],
        "roc_auc_ovr": auc,
        "baseline_f1_macro": baseline_f1,
        "por_classe": {
            c: {
                "precision": relatorio[c]["precision"],
                "recall": relatorio[c]["recall"],
                "f1": relatorio[c]["f1-score"],
                "suporte": relatorio[c]["support"],
            }
            for c in classes
        },
        "matriz_confusao": matriz.tolist(),
        "classes": list(classes),
    }


def main() -> None:
    X, y, n_bruto, n_dedup = carregar_dados()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    busca = construir_busca()
    busca.fit(X_train, y_train)
    modelo = busca.best_estimator_
    classes = sorted(y.unique())

    metricas = avaliar(modelo, X_train, y_train, X_test, y_test, classes)
    metricas["melhores_parametros"] = busca.best_params_
    metricas["melhor_f1_macro_cv"] = busca.best_score_
    metricas["n_treino"] = len(X_train)
    metricas["n_teste"] = len(X_test)
    metricas["n_bruto"] = n_bruto
    metricas["n_duplicatas_removidas"] = n_bruto - n_dedup

    joblib.dump(modelo, MODELO_PATH)
    METRICAS_PATH.write_text(json.dumps(metricas, indent=2, ensure_ascii=False))

    print(f"\nMelhores parâmetros: {busca.best_params_}")
    print(f"F1 macro (CV):   {busca.best_score_:.4f}")
    print(f"F1 macro (teste):{metricas['f1_macro']:.4f}  | baseline: {metricas['baseline_f1_macro']:.4f}")
    print(f"Acurácia (teste):{metricas['accuracy']:.4f}")
    print(f"ROC-AUC (OvR):   {metricas['roc_auc_ovr']:.4f}")
    print(f"Modelo salvo em: {MODELO_PATH}")
    print(f"Métricas em:     {METRICAS_PATH}")


if __name__ == "__main__":
    main()
