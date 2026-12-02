"""Testes da etapa 1: pequenos, rápidos e SEM precisar do MLflow.

PARA QUE SERVEM
    Pegam erros bobos antes de gastar tempo treinando: ficha quebrada, divisão de safras vazada, métrica errada.
    O CI do repositório roda estes testes a cada mudança. São os MESMOS testes do modelo de inadimplência, mais
    dois que fazem sentido para fraude: a taxa do evento é plausível e as variáveis 0/1 são mesmo 0 ou 1.

COMO RODAR:   pytest -q
"""
import numpy as np
import pandas as pd

from gerar_base import gerar_base
import pytest

from treino import (calcular_ks, carregar_ficha, carregar_variantes, dividir_fora_do_tempo, ficha_da_variante,
                    montar_modelo)


def test_ficha_tem_o_necessario():
    """A ficha precisa ter o que a plataforma vai ler. Se alguém apagar uma seção, o teste avisa."""
    ficha = carregar_ficha()
    for secao in ("ficha", "modelo", "negocio", "dados", "features"):
        assert secao in ficha, f"ficha sem a seção '{secao}'"
    assert ficha["modelo"]["nome_registro"]
    assert ficha["ficha"]["dono_do_negocio"], "a ficha precisa dizer quem é o dono do negócio"
    for f in ficha["features"]:
        assert f["sentido_esperado"] in ("aumenta", "reduz", "nenhum"), f"sentido inválido em {f['nome']}"


def test_features_da_ficha_existem_na_base():
    """Toda variável declarada na ficha precisa existir como coluna da base."""
    ficha = carregar_ficha()
    base = gerar_base(n=500)
    faltando = [f["nome"] for f in ficha["features"] if f["nome"] not in base.columns]
    assert not faltando, f"variáveis da ficha ausentes na base: {faltando}"


def test_divisao_nao_vaza_o_futuro():
    """Nenhuma safra do teste pode aparecer no treino, e todo teste vem DEPOIS do treino."""
    ficha = carregar_ficha()
    base = gerar_base(n=3000)
    treino, teste = dividir_fora_do_tempo(base, ficha["dados"]["safras_treino"], ficha["dados"]["safras_teste_fora_do_tempo"])
    assert len(treino) > 0 and len(teste) > 0
    assert set(treino.safra).isdisjoint(set(teste.safra))
    assert treino.safra.max() < teste.safra.min()


def test_ks_de_separacao_perfeita_e_aleatoria():
    """KS = 1 quando o score separa perfeitamente; perto de 0 quando é ruído."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    perfeito = np.array([0.1, 0.1, 0.2, 0.2, 0.8, 0.8, 0.9, 0.9])
    assert calcular_ks(y, perfeito) == 1.0

    rng = np.random.default_rng(0)
    y_grande = rng.integers(0, 2, 5000)
    ruido = rng.random(5000)
    assert calcular_ks(y_grande, ruido) < 0.1


def test_gerador_e_reprodutivel():
    """Mesma semente, mesma base. Sem isso, ninguém consegue reproduzir um resultado."""
    a = gerar_base(n=200, semente=7)
    b = gerar_base(n=200, semente=7)
    pd.testing.assert_frame_equal(a, b)


def test_taxa_de_fraude_plausivel():
    """Fraude é rara. Se a taxa sair de 0,5% a 8%, o gerador (ou, na vida real, a consulta) quebrou."""
    base = gerar_base(n=20000)
    taxa = base[carregar_ficha()["dados"]["alvo"]].mean()
    assert 0.005 < taxa < 0.08, f"taxa de fraude estranha: {taxa:.2%}"


def test_variaveis_binarias_sao_zero_ou_um():
    """dispositivo_novo, divergencia_endereco e solicitacao_madrugada são sim/não: só podem ser 0 ou 1."""
    base = gerar_base(n=2000)
    for col in ("dispositivo_novo", "divergencia_endereco", "solicitacao_madrugada"):
        assert set(base[col].unique()) <= {0, 1}, f"{col} tem valores fora de 0/1"


# ---------------------------------------------------------------- variantes (experimentos)
@pytest.mark.parametrize("nome", list(carregar_variantes()))
def test_cada_variante_treina_e_respeita_a_ficha(nome):
    """Toda variante: só usa variáveis da ficha, mantém tentativas_24h (a política de fraude tem uma regra com ela)
    e treina de verdade numa amostra pequena, devolvendo probabilidades válidas."""
    var = carregar_variantes()[nome]
    ficha = ficha_da_variante(carregar_ficha(), var)
    features = [f["nome"] for f in ficha["features"]]
    assert len(features) >= 2
    assert "tentativas_24h" in features, "a política de fraude usa tentativas_24h: a variante não pode tirá-la"
    base = gerar_base(n=3000)
    modelo = montar_modelo(var).fit(base[features].astype("float64"), base["fraude"])
    p = modelo.predict_proba(base[features].astype("float64"))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_variante_com_variavel_inexistente_e_recusada():
    with pytest.raises(AssertionError):
        ficha_da_variante(carregar_ficha(), {"algoritmo": "logit", "remover": ["variavel_que_nao_existe"]})
