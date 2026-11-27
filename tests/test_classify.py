"""Testes do endpoint `POST /classify` (classificador de intenção real — TP4)."""

import pytest

from ml.classificador import modelo_disponivel
from tests.conftest import auth_header

pytestmark = pytest.mark.skipif(
    not modelo_disponivel(),
    reason="modelo_intent.joblib ausente — rode `python fastapi/ml/treino.py`",
)


def test_classify_retorna_intent_e_confianca(client, token_alice):
    r = client.post(
        "/classify",
        json={"text": "I want to cancel my order"},
        headers=auth_header(token_alice),
    )
    assert r.status_code == 200
    corpo = r.json()
    assert isinstance(corpo["intent"], str) and corpo["intent"]
    assert 0.0 <= corpo["confidence"] <= 1.0


def test_classify_sem_token_401(client):
    r = client.post("/classify", json={"text": "hello"})
    assert r.status_code == 401


def test_classify_campo_extra_422(client, token_alice):
    r = client.post(
        "/classify",
        json={"text": "hello", "admin": True},
        headers=auth_header(token_alice),
    )
    assert r.status_code == 422


def test_classify_texto_vazio_422(client, token_alice):
    r = client.post(
        "/classify",
        json={"text": ""},
        headers=auth_header(token_alice),
    )
    assert r.status_code == 422
