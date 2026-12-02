"""Testes da política: cada teste é uma FRASE sobre o comportamento esperado.

PARA QUE SERVEM
    Congelam o que a política DEVE fazer. Se alguém mudar o YAML (ou o código) e quebrar uma regra de negócio,
    o teste falha antes de a mudança chegar à produção. Eles também servem de documentação: leia os nomes dos
    testes como se fossem as regras da política.

COMO RODAR:   pytest -q
"""
from pathlib import Path

import pandas as pd

from politica import aplicar_politica, campos_exigidos, carregar_politica

RAIZ = Path(__file__).resolve().parent.parent
POL = carregar_politica(RAIZ / "config" / "politica_cdc_energia.yaml")


def cliente(**mudancas) -> pd.DataFrame:
    """Monta um cliente "padrão" (bom pagador) e deixa você alterar só o que interessa em cada teste."""
    base = dict(p_mau=0.02, atrasos_fatura_12m=0, parcela_sobre_renda=0.05, valor_solicitado=2000, renda_mil=3.0)
    base.update(mudancas)
    return pd.DataFrame([base])


def rodar(**mudancas):
    return aplicar_politica(cliente(**mudancas), POL).iloc[0]


def test_aprovado_com_baixo_risco():
    r = rodar(p_mau=0.02)
    assert r.decisao == "aprovado" and r.limite_liberado > 0


def test_analise_na_faixa_do_meio():
    r = rodar(p_mau=0.09)
    assert r.decisao == "analise" and r.limite_liberado == 0   # quem não foi aprovado não recebe limite


def test_negado_por_score_alto():
    assert rodar(p_mau=0.20).decisao == "negado_score"


def test_regra_eliminatoria_vence_score_bom():
    r = rodar(p_mau=0.01, atrasos_fatura_12m=4)                # score ótimo, mas 4 atrasos
    assert r.decisao == "negado_regra" and r.motivo == "atrasos_fatura_recentes"


def test_limite_nunca_passa_do_solicitado():
    assert rodar(p_mau=0.02, valor_solicitado=800).limite_liberado <= 800


def test_limite_respeita_o_teto_do_produto():
    assert rodar(p_mau=0.02, valor_solicitado=6000, renda_mil=15).limite_liberado <= 6000


def test_faixa_de_risco_pior_libera_menos():
    bom = rodar(p_mau=0.02, valor_solicitado=6000, renda_mil=5).limite_liberado
    pior = rodar(p_mau=0.05, valor_solicitado=6000, renda_mil=5).limite_liberado
    assert pior < bom


def test_corte_e_inclusivo():
    """Exatamente no corte (0,06) ainda é aprovado: 'aprovar_ate' inclui o valor."""
    assert rodar(p_mau=0.06).decisao == "aprovado"


def test_campos_exigidos_incluem_regras_e_limite():
    assert {"atrasos_fatura_12m", "parcela_sobre_renda", "valor_solicitado", "renda_mil"} <= campos_exigidos(POL)

def test_limite_nunca_passa_de_5000():
    assert rodar(p_mau=0.02, valor_solicitado=9000, renda_mil=20).limite_liberado <= 5000
