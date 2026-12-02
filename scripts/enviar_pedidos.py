"""Envia pedidos de crédito de teste para a API, para você VER o sistema funcionando e encher o log.

PARA QUE SERVE ESTE ARQUIVO
    Simula o sistema de originação: pega clientes da base sintética (safras de teste) e chama POST /decidir
    um a um. Cada chamada grava uma linha em decisoes.db, que é a matéria-prima do monitoramento (etapa 6).

COMO RODAR (API de pé em outra janela). Todos aceitam --modelo <chave do catálogo> (padrão: CDC).
    python scripts/enviar_pedidos.py 200            # envia 200 clientes
    python scripts/enviar_pedidos.py 200 --modelo fraude_solicitacao --deriva   # "ataque de fraude" na API 8001
    python scripts/enviar_pedidos.py 200 --deriva   # clientes mais arriscados: simula a carteira piorando
    python scripts/enviar_pedidos.py 600 --desfechos            # também grava desfechos.csv (fase B)
    python scripts/enviar_pedidos.py 600 --desfechos --embaralhar   # desfechos sem relação com o score: o modelo "piorou"

SOBRE --desfechos: em produção o desfecho (inadimpliu ou não) chega meses depois, de outro sistema. Aqui a base
sintética já sabe a resposta; gravamos (hash do cliente, inadimplente) para simular essa chegada tardia.
"""
import argparse
import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

import sys

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402
from registro_decisoes import hash_cliente  # noqa: E402


def piorar(df: pd.DataFrame) -> pd.DataFrame:
    """Mudança proposital de perfil, para o monitor detectar. Mexe só nas colunas que o modelo tem."""
    df = df.copy()
    if "atrasos_fatura_12m" in df:                   # CDC: carteira piorando (mais atrasos, score menor)
        df["atrasos_fatura_12m"] = df["atrasos_fatura_12m"] + 1
        df["score_externo"] = (df["score_externo"] - 80).clip(lower=0)
    if "dispositivo_novo" in df:                     # fraude: ataque com aparelhos novos, de madrugada, em rajada
        rng = np.random.default_rng()
        df["dispositivo_novo"] = np.where(rng.random(len(df)) < 0.4, 1, df["dispositivo_novo"])
        df["solicitacao_madrugada"] = np.where(rng.random(len(df)) < 0.25, 1, df["solicitacao_madrugada"])
        df["tentativas_24h"] = df["tentativas_24h"] + rng.poisson(0.6, len(df))
        df["dias_desde_troca_telefone"] = (df["dias_desde_troca_telefone"] * 0.4).round()
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--deriva", action="store_true", help="piora a carteira (mais atrasos, score menor)")
    ap.add_argument("--desfechos", action="store_true", help="grava desfechos.csv (simula o desfecho real chegando)")
    ap.add_argument("--embaralhar", action="store_true", help="com --desfechos: quebra a relação score-desfecho")
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()

    info = info_modelo(args.modelo)
    url = os.getenv("API_URL") or info["api_url"]
    alvo = info.get("alvo", "inadimplente")
    df = pd.read_csv(os.getenv("BASE_CSV") or info["base_csv"])
    df = df[df.safra >= "2025-10"].sample(args.n, random_state=None).reset_index(drop=True)
    if args.deriva:
        df = piorar(df)

    # Campos enviados: tudo menos safra, alvo e identificadores da base (id_contrato, id_solicitacao...).
    campos = [c for c in df.columns if c not in ("safra", alvo) and not c.startswith("id_")]
    resumo, desfechos = {}, []
    segredo = os.getenv("SEGREDO_HASH", "segredo-so-para-desenvolvimento")   # o MESMO da API, para o hash casar
    y = df[alvo].to_numpy()
    if args.embaralhar:
        y = pd.Series(y).sample(frac=1.0, random_state=7).to_numpy()
    with httpx.Client(base_url=url, timeout=10) as cli:
        for i, linha in df.iterrows():
            id_cliente = f"cliente-{i}-{os.getpid()}"
            corpo = {"id_cliente": id_cliente, **{c: float(linha[c]) for c in campos}}
            r = cli.post("/decidir", json=corpo)
            r.raise_for_status()
            d = r.json()["decisao"]
            resumo[d] = resumo.get(d, 0) + 1
            desfechos.append({"id_cliente_hash": hash_cliente(id_cliente, segredo), "inadimplente": int(y[i])})
    print(f"{args.n} pedidos enviados para {info['chave']} ({url}):", resumo)
    if args.desfechos:   # o desfecho vai na coluna "inadimplente" (= evento ruim), a que o desempenho real lê
        destino = RAIZ / ("desfechos.csv" if info["chave"] == "cdc_energia" else f"desfechos_{info['chave']}.csv")
        pd.DataFrame(desfechos).to_csv(destino, mode="a", header=not destino.exists(), index=False)
        print(f"{len(desfechos)} desfechos gravados em {destino.name}")


if __name__ == "__main__":
    main()
