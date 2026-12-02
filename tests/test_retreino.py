"""Testes da regra de retreino e das métricas configuráveis do desempenho real.

COMO RODAR:   pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from desempenho_real import avaliar_metricas, esperadas_do_mlflow, metricas_configuradas
from retreino import decidir_retreino

CFG = {"retreino": {"ativo": True,
                    "gatilhos": {"desempenho_real_em": ["acao"], "idade_maxima_dias": 180},
                    "intervalo_minimo_dias": 30, "uma_candidata_pendente_por_vez": True}}


def decidir(status=None, idade=10, dias_ultimo=None, pendente=False, cfg=CFG):
    return decidir_retreino(cfg, status, idade, dias_ultimo, pendente)


# ------------------------------------------------------------------ regra de retreino
def test_sem_gatilho_nao_retreina():
    assert decidir(status="ok")["retreinar"] is False


def test_desempenho_em_acao_dispara():
    d = decidir(status="acao")
    assert d["retreinar"] and "acao" in d["motivos"][0]


def test_atencao_nao_dispara_quando_so_acao_esta_configurada():
    assert decidir(status="atencao")["retreinar"] is False


def test_sem_desfechos_ou_insuficiente_nao_dispara():
    assert decidir(status=None)["retreinar"] is False
    assert decidir(status="insuficiente")["retreinar"] is False


def test_modelo_velho_dispara_mesmo_sem_alerta():
    d = decidir(status="ok", idade=200)
    assert d["retreinar"] and "200 dias" in d["motivos"][0]


def test_dois_gatilhos_listam_os_dois_motivos():
    assert len(decidir(status="acao", idade=200)["motivos"]) == 2


def test_intervalo_minimo_bloqueia_mesmo_com_acao():
    d = decidir(status="acao", dias_ultimo=5)
    assert d["retreinar"] is False and "mínimo" in d["bloqueio"]


def test_candidata_pendente_bloqueia():
    d = decidir(status="acao", pendente=True)
    assert d["retreinar"] is False and "candidata" in d["bloqueio"]


def test_desligado_no_yaml_nunca_retreina():
    cfg = {"retreino": {**CFG["retreino"], "ativo": False}}
    assert decidir(status="acao", cfg=cfg)["retreinar"] is False


def test_sem_secao_retreino_no_yaml_e_desligado():
    assert decidir(status="acao", cfg={})["retreinar"] is False


# ------------------------------------------------------------------ métricas configuráveis
RNG = np.random.default_rng(3)


def cenario(n, forca):
    y = RNG.binomial(1, 0.07, n)
    p = np.clip(0.07 + forca * (y - 0.07) + RNG.normal(0, 0.05, n), 0.001, 0.99)
    ids = [f"h{i}" for i in range(n)]
    return (pd.DataFrame({"id_cliente_hash": ids, "p_mau": p}),
            pd.DataFrame({"id_cliente_hash": ids, "inadimplente": y}))


def cfg_metricas(*itens):
    return {"desempenho_real": {"minimo_desfechos": 500, "metricas": list(itens)}}


AUC = {"nome": "auc", "piora_atencao": 0.05, "piora_acao": 0.10}
BRIER = {"nome": "brier", "piora_atencao": 0.01, "piora_acao": 0.02}


def test_yaml_antigo_sem_lista_vira_so_auc():
    cfg = {"desempenho_real": {"minimo_desfechos": 500, "queda_auc_atencao": 0.05, "queda_auc_acao": 0.10}}
    assert [m["nome"] for m in metricas_configuradas(cfg)] == ["auc"]


def test_metrica_desconhecida_e_recusada():
    with pytest.raises(ValueError, match="desconhecida"):
        metricas_configuradas(cfg_metricas({"nome": "inventada", "piora_atencao": 1, "piora_acao": 2}))


def test_modelo_bom_fica_ok_e_modelo_sem_poder_pede_acao():
    dec, des = cenario(4000, 0.5)
    assert avaliar_metricas(dec, des, {"auc": 0.70}, cfg_metricas(AUC))["status"] == "ok"
    dec, des = cenario(4000, 0.0)
    assert avaliar_metricas(dec, des, {"auc": 0.70}, cfg_metricas(AUC))["status"] == "acao"


def test_status_geral_e_o_pior_entre_as_metricas():
    dec, des = cenario(4000, 0.5)             # AUC bom, mas dizemos que o Brier esperado era bem menor
    r = avaliar_metricas(dec, des, {"auc": 0.70, "brier": 0.0}, cfg_metricas(AUC, BRIER))
    assert r["metricas"]["auc"]["status"] == "ok"
    assert r["metricas"]["brier"]["piora"] > 0          # Brier maior que o esperado = piora
    assert r["status"] == r["metricas"]["brier"]["status"]


def test_brier_menor_que_o_esperado_nao_e_piora():
    dec, des = cenario(4000, 0.5)
    r = avaliar_metricas(dec, des, {"brier": 0.5}, cfg_metricas(BRIER))   # esperado alto: real é melhor
    assert r["metricas"]["brier"]["piora"] < 0 and r["status"] == "ok"


def test_poucos_desfechos_nao_opinam():
    dec, des = cenario(300, 0.5)
    assert avaliar_metricas(dec, des, {"auc": 0.70}, cfg_metricas(AUC))["status"] == "insuficiente"


def test_esperada_ausente_no_mlflow_da_erro_claro():
    with pytest.raises(ValueError, match="auc_oot"):
        esperadas_do_mlflow({"ks_oot": 0.3}, cfg_metricas(AUC))


# ------------------------------------------------------------------ motivo da reprovação do gate
def test_le_os_nomes_dos_testes_que_falharam():
    from gate_runner import testes_que_falharam
    saida = ("..F.F\n=== short test summary info ===\n"
             "FAILED gate/test_gate_modelo.py::test_calibracao_taxa_de_mau - AssertionError: 0.04 > 0.02\n"
             "FAILED gate/test_gate_modelo.py::test_sentido_de_negocio - AssertionError\n2 failed, 7 passed")
    assert testes_que_falharam(saida) == ["test_calibracao_taxa_de_mau", "test_sentido_de_negocio"]


def test_gate_aprovado_nao_tem_testes_falhos():
    from gate_runner import testes_que_falharam
    assert testes_que_falharam(".........\n9 passed in 3s") == []
