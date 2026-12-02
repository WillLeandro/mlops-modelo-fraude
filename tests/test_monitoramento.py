"""Testes do monitoramento: garantem que o PSI e a classificação se comportam como a teoria diz.

COMO RODAR:   pytest -q
"""
import numpy as np
import pandas as pd

from monitoramento import classificar_psi, classificar_variacao, comparar, indicadores, psi

CFG = {"minimo_decisoes": 100, "psi": {"psi_atencao": 0.10, "psi_acao": 0.25, "faixas": 10},
       "negocio": {"variacao_atencao": 0.10, "variacao_acao": 0.20}}
RNG = np.random.default_rng(0)


def carteira(n, deslocamento=0.0):
    """Carteira sintética de uma variável 'x'. Deslocamento > 0 = carteira mais arriscada."""
    x = RNG.normal(0, 1, n) + deslocamento
    p = 1 / (1 + np.exp(-(-3 + 0.5 * x)))
    d = np.where(p <= 0.06, "aprovado", "negado_score")
    return pd.DataFrame({"x": x, "p_mau": p, "decisao": d, "limite_liberado": np.where(d == "aprovado", 1000.0, 0.0)})


def test_psi_de_amostras_iguais_e_quase_zero():
    a = RNG.normal(0, 1, 5000)
    assert psi(a, a) < 1e-6


def test_psi_cresce_com_o_deslocamento():
    ref = RNG.normal(0, 1, 5000)
    pequeno, grande = psi(ref, RNG.normal(0.2, 1, 5000)), psi(ref, RNG.normal(1.0, 1, 5000))
    assert pequeno < grande and grande > 0.25


def test_psi_aguenta_variavel_discreta_com_poucos_valores():
    ref = RNG.choice([0, 1, 2], 3000, p=[0.8, 0.15, 0.05])
    assert psi(ref, RNG.choice([0, 1, 2], 3000, p=[0.5, 0.3, 0.2])) > 0.1


def test_classificacao_pelos_limites():
    assert classificar_psi(0.05, CFG) == "ok"
    assert classificar_psi(0.10, CFG) == "atencao"      # limite é inclusivo
    assert classificar_psi(0.25, CFG) == "acao"
    assert classificar_variacao(-0.25, CFG) == "acao"   # queda e alta contam igual (módulo)


def test_poucas_decisoes_nao_geram_alerta():
    r = comparar(carteira(5000), carteira(50), ["x"], CFG)
    assert r["status_geral"] == "insuficiente"


def test_carteira_estavel_fica_ok():
    r = comparar(carteira(8000), carteira(2000), ["x"], CFG)
    assert r["status_geral"] == "ok"


def test_carteira_que_piora_dispara_acao():
    r = comparar(carteira(8000), carteira(2000, deslocamento=1.0), ["x"], CFG)
    assert r["status_geral"] == "acao" and r["alertas_acao"] >= 1
    assert r["csi"]["x"]["status"] == "acao"               # o CSI aponta ONDE mudou


def test_indicadores_basicos():
    df = pd.DataFrame({"decisao": ["aprovado", "aprovado", "negado_score", "analise"],
                       "limite_liberado": [1000.0, 2000.0, 0.0, 0.0], "p_mau": [0.02, 0.04, 0.2, 0.1]})
    i = indicadores(df)
    assert i["taxa_aprovacao"] == 0.5 and i["limite_medio_aprovados"] == 1500.0
