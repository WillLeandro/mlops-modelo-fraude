"""Testes do alerta e da fase B (desempenho real).

COMO RODAR:   pytest -q
"""
import json

import numpy as np
import pandas as pd

import alertas
from desempenho_real import avaliar_metricas, ks

CFG = {"alertas": {"niveis_que_alertam": ["acao"]},
       "desempenho_real": {"minimo_desfechos": 500,
                           "metricas": [{"nome": "auc", "piora_atencao": 0.05, "piora_acao": 0.10}]}}
RNG = np.random.default_rng(1)


def cenario(n, forca):
    """forca = quanto o score realmente separa maus de bons (0 = aleatório)."""
    y = RNG.binomial(1, 0.07, n)
    p = np.clip(0.07 + forca * (y - 0.07) + RNG.normal(0, 0.05, n), 0.001, 0.99)
    ids = [f"h{i}" for i in range(n)]
    return (pd.DataFrame({"id_cliente_hash": ids, "p_mau": p}),
            pd.DataFrame({"id_cliente_hash": ids, "inadimplente": y}))


def test_modelo_que_separa_bem_fica_ok():
    dec, des = cenario(4000, 0.5)
    r = avaliar_metricas(dec, des, {"auc": 0.70}, CFG)
    assert r["status"] == "ok" and r["metricas"]["auc"]["real"] > 0.70


def test_modelo_que_perdeu_o_poder_dispara_acao():
    dec, des = cenario(4000, 0.0)                      # score sem relação com o desfecho: AUC ~ 0,5
    assert avaliar_metricas(dec, des, {"auc": 0.70}, CFG)["status"] == "acao"


def test_poucos_desfechos_nao_opinam():
    dec, des = cenario(300, 0.5)
    assert avaliar_metricas(dec, des, {"auc": 0.70}, CFG)["status"] == "insuficiente"


def test_desfecho_sem_decisao_correspondente_e_ignorado():
    dec, des = cenario(3000, 0.5)
    des.loc[:1499, "id_cliente_hash"] = "sem-par-" + des.loc[:1499, "id_cliente_hash"]   # metade sem par
    assert avaliar_metricas(dec, des, {"auc": 0.70}, CFG)["n_desfechos"] == 1500


def test_ks_de_separacao_perfeita_e_um():
    assert ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_alerta_grava_no_log(tmp_path, monkeypatch):
    monkeypatch.setattr(alertas, "CAMINHO_LOG", tmp_path / "alertas.log")
    monkeypatch.delenv("ALERTA_WEBHOOK_URL", raising=False)
    alertas.emitir_alerta("monitoramento", "acao", "PSI alto", "4")
    linha = json.loads((tmp_path / "alertas.log").read_text(encoding="utf-8").splitlines()[0])
    assert linha["status"] == "acao" and linha["versao_modelo"] == "4"


def test_so_alerta_nos_niveis_configurados():
    assert alertas.deve_alertar("acao", CFG) and not alertas.deve_alertar("atencao", CFG)
