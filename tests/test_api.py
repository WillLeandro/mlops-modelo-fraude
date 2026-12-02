"""Testes da API: usam um modelo FALSO, então rodam sem MLflow (e portanto também no CI).

PARA QUE SERVEM
    Provam o COMPORTAMENTO da API: decide certo, valida entrada, grava o log sem expor o cliente e, o mais
    importante, dá a MESMA resposta que a simulação em lote (teste de paridade).

COMO RODAR:   pytest -q
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import criar_app
from politica import aplicar_politica, carregar_politica
from registro_decisoes import hash_cliente

RAIZ = Path(__file__).resolve().parent.parent
POL = carregar_politica(RAIZ / "config" / "politica_cdc_energia.yaml")
FEATURES = ["idade", "renda_mil", "valor_medio_fatura", "meses_titular_conta", "atrasos_fatura_12m",
            "score_externo", "valor_solicitado", "prazo_meses", "parcela_sobre_renda", "parcela_sobre_fatura"]
SEGREDO = "segredo-de-teste"


class ModeloFalso:
    """Faz de conta que é o modelo do MLflow: risco sobe 2 pontos por atraso e cai com o score externo.
    Só precisa ter .predict(DataFrame) devolvendo (n, 2), como o modelo real."""
    def predict(self, df):
        p = np.clip(0.02 + 0.02 * df["atrasos_fatura_12m"] - 0.00005 * (df["score_externo"] - 500), 0.001, 0.99)
        return np.column_stack([1 - p, p]).astype(float)


def pedido(**mudancas):
    base = dict(id_cliente="cliente-123", idade=40, renda_mil=3.0, valor_medio_fatura=200, meses_titular_conta=48,
                atrasos_fatura_12m=0, score_externo=600, valor_solicitado=2000, prazo_meses=12,
                parcela_sobre_renda=0.05, parcela_sobre_fatura=0.3)
    base.update(mudancas)
    return base


@pytest.fixture()
def api(tmp_path):
    db = str(tmp_path / "decisoes.db")
    app = criar_app(ModeloFalso(), FEATURES, "7", POL, caminho_db=db, segredo=SEGREDO)
    return TestClient(app), db


def test_saude_mostra_versoes(api):
    cli, _ = api
    r = cli.get("/saude").json()
    assert r["versao_modelo"] == "7" and r["versao_politica"] == POL["politica"]["versao"]


def test_cliente_bom_e_aprovado_com_limite(api):
    cli, _ = api
    r = cli.post("/decidir", json=pedido()).json()
    assert r["decisao"] == "aprovado" and r["limite_liberado"] > 0


def test_regra_eliminatoria_nega(api):
    cli, _ = api
    r = cli.post("/decidir", json=pedido(atrasos_fatura_12m=5)).json()
    assert r["decisao"] == "negado_regra"


def test_entrada_incompleta_e_rejeitada(api):
    cli, _ = api
    incompleto = pedido()
    del incompleto["score_externo"]
    assert cli.post("/decidir", json=incompleto).status_code == 422     # 422 = entrada inválida


def test_entrada_com_texto_no_lugar_de_numero_e_rejeitada(api):
    cli, _ = api
    assert cli.post("/decidir", json=pedido(renda_mil="muito")).status_code == 422


def test_log_grava_hash_e_nao_o_id_do_cliente(api):
    cli, db = api
    cli.post("/decidir", json=pedido(id_cliente="123.456.789-00"))
    with sqlite3.connect(db) as con:
        linhas = con.execute("SELECT * FROM decisoes").fetchall()
        tudo = " ".join(str(c) for c in linhas[0])
    assert len(linhas) == 1
    assert "123.456.789-00" not in tudo                                   # o id puro NÃO está no banco
    assert hash_cliente("123.456.789-00", SEGREDO) in tudo                # só o hash
    assert "7" in [str(c) for c in linhas[0]]                             # versão do modelo registrada


def test_paridade_online_igual_ao_lote(api):
    """O que a API decide cliente a cliente == o que a função de lote decide para todos de uma vez."""
    cli, _ = api
    clientes = [pedido(atrasos_fatura_12m=a, score_externo=s, valor_solicitado=v)
                for a, s, v in [(0, 700, 1500), (1, 520, 3000), (2, 480, 800), (6, 650, 2500), (0, 300, 6000)]]
    online = [cli.post("/decidir", json=c).json() for c in clientes]

    df = pd.DataFrame(clientes)[FEATURES].astype("float64")
    df["p_mau"] = ModeloFalso().predict(df)[:, 1]
    lote = aplicar_politica(df, POL)

    assert [o["decisao"] for o in online] == list(lote.decisao)
    assert [o["limite_liberado"] for o in online] == list(lote.limite_liberado)


def test_api_nao_sobe_se_politica_exige_campo_que_o_modelo_nao_recebe(tmp_path):
    with pytest.raises(RuntimeError, match="exige campos"):
        criar_app(ModeloFalso(), [f for f in FEATURES if f != "atrasos_fatura_12m"], "7", POL,
                  caminho_db=str(tmp_path / "x.db"))
