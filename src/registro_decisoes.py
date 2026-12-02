"""Log de decisões de crédito: uma linha por pedido respondido pela API.

PARA QUE SERVE ESTE ARQUIVO
    Guarda, para cada decisão: quando foi, qual cliente (protegido), qual versão do modelo e da política
    decidiu, a entrada completa, o resultado e a parcela liberada. É a trilha de auditoria e também a
    fonte do monitoramento.

PROTEÇÃO DO CLIENTE (LGPD)
    O identificador nunca é gravado em claro: vai um HMAC (hash com uma chave secreta). Sem a chave não
    dá para reverter nem para testar "será que é o cliente 123?" por força bruta. Com a chave, a empresa
    consegue localizar as decisões de um cliente (recalcula o hash e busca). Em produção, a chave fica em
    um cofre (Secrets Manager), nunca no código.

POR QUE SQLITE AQUI
    Zero instalação, um arquivo só, ótimo para aprender. Em produção seria um banco gerenciado (Postgres/RDS),
    mas a ideia é a mesma: uma tabela, uma linha por decisão.

MUDANÇA DE ESQUEMA (parcela_liberada)
    Bancos criados antes desta coluna existir ganham a coluna sozinhos ao subir a API (ALTER TABLE).
    As decisões antigas ficam com a parcela vazia (NULL): o passado não é reescrito.

VÁRIOS MODELOS NO MESMO LOG (coluna modelo)
    Cada API (CDC na porta 8000, fraude na 8001) grava aqui o NOME DO MODELO NO MLFLOW. Assim um log só serve a
    todos, e o monitoramento filtra pelo modelo. Linhas de antes desta coluna ficam com NULL no banco e, ao ler,
    são atribuídas ao modelo do CDC (o único que existia): veja MODELO_LEGADO em src/catalogo.py.
"""
import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timezone

MODELO_LEGADO = "modelo_score_cdc_energia"     # mesmo valor de catalogo.MODELO_LEGADO

COLUNAS = ["ts_utc", "modelo", "id_cliente_hash", "versao_modelo", "versao_politica", "entrada_json",
           "p_mau", "decisao", "motivo", "limite_liberado", "parcela_liberada"]


def hash_cliente(id_cliente: str, segredo: str) -> str:
    """HMAC-SHA256 do identificador do cliente. Mesmo id + mesma chave = mesmo hash (permite buscar)."""
    return hmac.new(segredo.encode("utf-8"), id_cliente.encode("utf-8"), hashlib.sha256).hexdigest()


def iniciar_banco(caminho: str) -> None:
    """Cria a tabela se ainda não existir e acrescenta colunas novas (pode ser chamada toda vez que a API sobe)."""
    with sqlite3.connect(caminho) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS decisoes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                id_cliente_hash TEXT NOT NULL,
                versao_modelo TEXT NOT NULL,
                versao_politica TEXT NOT NULL,
                entrada_json TEXT NOT NULL,
                p_mau REAL NOT NULL,
                decisao TEXT NOT NULL,
                motivo TEXT NOT NULL,
                limite_liberado REAL NOT NULL,
                parcela_liberada REAL,
                modelo TEXT
            )""")
        existentes = {linha[1] for linha in con.execute("PRAGMA table_info(decisoes)")}
        if "parcela_liberada" not in existentes:                  # banco antigo: acrescenta a coluna
            con.execute("ALTER TABLE decisoes ADD COLUMN parcela_liberada REAL")
        if "modelo" not in existentes:                            # banco de antes do catálogo de modelos
            con.execute("ALTER TABLE decisoes ADD COLUMN modelo TEXT")


def gravar_decisao(caminho: str, *, modelo: str = MODELO_LEGADO, id_cliente_hash: str, versao_modelo: str, versao_politica: str,
                   entrada: dict, p_mau: float, decisao: str, motivo: str, limite: float,
                   parcela: float | None = None) -> None:
    """Insere uma linha. A entrada vai como JSON para reproduzir a decisão depois, se preciso."""
    with sqlite3.connect(caminho) as con:
        con.execute(
            f"INSERT INTO decisoes ({', '.join(COLUNAS)}) VALUES ({', '.join('?' * len(COLUNAS))})",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), modelo, id_cliente_hash, str(versao_modelo),
             str(versao_politica), json.dumps(entrada, sort_keys=True), float(p_mau), decisao, motivo,
             float(limite), None if parcela is None else float(parcela)))


def ler_decisoes(caminho: str, modelo: str | None = None):
    """Decisões como DataFrame (usado pelo monitoramento). Com `modelo`, só as daquele modelo (nome no MLflow)."""
    import pandas as pd
    with sqlite3.connect(caminho) as con:
        log = pd.read_sql_query("SELECT * FROM decisoes ORDER BY id", con)
    log["modelo"] = log["modelo"].fillna(MODELO_LEGADO) if "modelo" in log else MODELO_LEGADO
    log["versao_modelo"] = log["versao_modelo"].astype(str)
    return log[log["modelo"] == modelo].reset_index(drop=True) if modelo else log
