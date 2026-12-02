"""Testes da plataforma MULTIMODELO: catálogo, política de fraude, API e log com vários modelos.

PARA QUE SERVEM
    Garantem que um modelo novo no catálogo "encaixa" no mesmo código: arquivos existem e são válidos, a política
    de fraude decide com os nomes dela (seguir / revisar / bloquear), a API grava o modelo certo no log e o
    monitoramento separa os modelos. Rodam sem MLflow (modelo falso), então também no CI.
"""
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from api import criar_app
from catalogo import MODELO_LEGADO, caminho_referencia, chave_do_registro, chaves, modelo
from monitoramento import indicadores
from politica import aplicar_politica, campos_exigidos, carregar_politica, rotulos, tem_limite
from registro_decisoes import gravar_decisao, iniciar_banco, ler_decisoes

FEATURES_FRAUDE = ["idade", "renda_mil", "meses_titular_conta", "score_externo", "valor_solicitado",
                   "valor_sobre_renda", "dias_desde_troca_telefone", "tentativas_24h", "dispositivo_novo",
                   "divergencia_endereco", "solicitacao_madrugada"]


# ------------------------------------------------------------------ catálogo
@pytest.mark.parametrize("chave", chaves())
def test_cada_modelo_do_catalogo_tem_arquivos_validos(chave):
    info = modelo(chave)
    for campo in ("politica", "gate", "monitoramento"):
        assert Path(info[campo]).exists(), f"{chave}: falta o arquivo de {campo} ({info[campo]})"
    carregar_politica(info["politica"])                                  # valida a política
    gate = yaml.safe_load(open(info["gate"], encoding="utf-8"))
    assert {"auc_minimo", "ks_minimo", "diferenca_max_taxa_mau"} <= set(gate["desempenho"])
    mon = yaml.safe_load(open(info["monitoramento"], encoding="utf-8"))
    assert {"minimo_decisoes", "psi", "negocio"} <= set(mon)
    assert info["api_url"].startswith("http")


def test_nomes_no_mlflow_e_portas_nao_se_repetem():
    infos = [modelo(c) for c in chaves()]
    nomes = [i["nome_registro"] for i in infos]
    portas = [urlparse(i["api_url"]).port for i in infos]
    assert len(set(nomes)) == len(nomes), f"dois modelos com o mesmo nome no MLflow: {nomes}"
    assert len(set(portas)) == len(portas), f"duas APIs na mesma porta: {portas}"


def test_sem_chave_vale_o_modelo_padrao_e_ida_e_volta_pelo_nome():
    assert modelo()["chave"] == "cdc_energia"                            # comandos antigos, sem --modelo
    for c in chaves():
        assert chave_do_registro(modelo(c)["nome_registro"]) == c
    with pytest.raises(KeyError):
        modelo("modelo_que_nao_existe")


def test_referencia_fica_numa_pasta_por_modelo():
    assert caminho_referencia("fraude_solicitacao", "3").parts[-2:] == ("fraude_solicitacao", "referencia_v3.csv")


# ------------------------------------------------------------------ política de fraude
POL_FRAUDE = carregar_politica(modelo("fraude_solicitacao")["politica"])
POL_CDC = carregar_politica(modelo("cdc_energia")["politica"])


def test_politica_de_fraude_usa_os_nomes_dela_e_nao_tem_limite():
    df = pd.DataFrame({"p_mau": [0.01, 0.07, 0.30, 0.01], "tentativas_24h": [0, 0, 0, 4]})
    r = aplicar_politica(df, POL_FRAUDE)
    assert list(r.decisao) == ["seguir", "revisar", "bloquear", "bloquear_regra"]
    assert r.motivo.iloc[3] == "muitas_tentativas_24h"
    assert (r.limite_liberado == 0).all() and not tem_limite(POL_FRAUDE)


def test_cdc_continua_com_os_nomes_de_sempre():
    assert rotulos(POL_CDC)["aprovado"] == "aprovado" and tem_limite(POL_CDC)
    assert {"valor_solicitado", "renda_mil"} <= campos_exigidos(POL_CDC)
    assert campos_exigidos(POL_FRAUDE) == {"tentativas_24h"}             # sem limite: não exige renda nem valor


def test_rotulos_repetidos_sao_recusados(tmp_path):
    ruim = {**POL_FRAUDE, "rotulos": {**POL_FRAUDE["rotulos"], "analise": "seguir"}}
    caminho = tmp_path / "p.yaml"
    caminho.write_text(yaml.safe_dump(ruim), encoding="utf-8")
    with pytest.raises(AssertionError):
        carregar_politica(caminho)


def test_indicadores_usam_a_decisao_boa_de_cada_modelo():
    df = pd.DataFrame({"decisao": ["seguir", "seguir", "bloquear", "revisar"], "p_mau": [0.01, 0.03, 0.4, 0.07],
                       "limite_liberado": [0, 0, 0, 0]})
    ind = indicadores(df, aprovado="seguir", com_limite=False)
    assert ind == {"taxa_aprovacao": 0.5, "p_mau_medio_aprovados": pytest.approx(0.02)}


# ------------------------------------------------------------------ API e log com dois modelos
class FraudeFalso:
    def predict(self, df):
        p = np.clip(0.01 + 0.05 * df["dispositivo_novo"] + 0.04 * df["solicitacao_madrugada"], 0, 1)
        return np.column_stack([1 - p, p])


def pedido_fraude(**m):
    base = dict(id_cliente="c-1", idade=35, renda_mil=3.0, meses_titular_conta=40, score_externo=600,
                valor_solicitado=2000, valor_sobre_renda=0.67, dias_desde_troca_telefone=300, tentativas_24h=0,
                dispositivo_novo=0, divergencia_endereco=0, solicitacao_madrugada=0)
    return {**base, **m}


def test_api_de_fraude_decide_com_os_nomes_dela_e_grava_o_modelo(tmp_path):
    db = str(tmp_path / "decisoes.db")
    app = criar_app(FraudeFalso(), FEATURES_FRAUDE, "1", POL_FRAUDE, caminho_db=db,
                    nome_modelo="modelo_fraude_solicitacao", alias="champion")
    cli = TestClient(app)
    assert cli.get("/saude").json()["modelo"] == "modelo_fraude_solicitacao"
    assert cli.post("/decidir", json=pedido_fraude()).json()["decisao"] == "seguir"
    r = cli.post("/decidir", json=pedido_fraude(dispositivo_novo=1, solicitacao_madrugada=1)).json()
    assert r["decisao"] == "revisar" and r["limite_liberado"] is None and r["parcela_liberada"] is None
    log = ler_decisoes(db, modelo="modelo_fraude_solicitacao")
    assert len(log) == 2 and set(log.modelo) == {"modelo_fraude_solicitacao"}


def test_log_antigo_sem_coluna_modelo_vira_cdc(tmp_path):
    """Banco criado antes do catálogo: ganha a coluna sozinho e as linhas velhas contam como CDC."""
    db = str(tmp_path / "velho.db")
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE decisoes (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT, id_cliente_hash TEXT,
                       versao_modelo TEXT, versao_politica TEXT, entrada_json TEXT, p_mau REAL, decisao TEXT,
                       motivo TEXT, limite_liberado REAL)""")
        con.execute("INSERT INTO decisoes (ts_utc, id_cliente_hash, versao_modelo, versao_politica, entrada_json, "
                    "p_mau, decisao, motivo, limite_liberado) VALUES ('2026-01-01', 'h', '1', '1.0', '{}', 0.05, "
                    "'aprovado', 'dentro_do_corte', 1000)")
    iniciar_banco(db)                                                     # o que a API faz ao subir
    gravar_decisao(db, modelo="modelo_fraude_solicitacao", id_cliente_hash="x", versao_modelo="1",
                   versao_politica="1.0.0", entrada={}, p_mau=0.02, decisao="seguir", motivo="dentro_do_corte",
                   limite=0)
    assert len(ler_decisoes(db)) == 2
    assert list(ler_decisoes(db, modelo=MODELO_LEGADO).decisao) == ["aprovado"]
    assert list(ler_decisoes(db, modelo="modelo_fraude_solicitacao").decisao) == ["seguir"]


def test_erros_do_gate_tambem_contam_como_motivo():
    """Teste que nem rodou (ex.: base não encontrada) aparece como 'nome (erro)', e não some do motivo."""
    from gate_runner import testes_que_falharam
    saida = ("ERROR gate/test_gate_modelo.py::test_auc_acima_do_piso - FileNotFoundError: base\n"
             "FAILED gate/test_gate_modelo.py::test_sem_sobreajuste - AssertionError: sobreajuste\n1 failed")
    assert testes_que_falharam(saida) == ["test_auc_acima_do_piso (erro)", "test_sem_sobreajuste"]
