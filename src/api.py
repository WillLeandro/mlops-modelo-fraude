"""API de decisão de crédito (FastAPI): recebe um pedido, devolve decisão e limite, e registra tudo.

PARA QUE SERVE ESTE ARQUIVO
    É o "caixa eletrônico" do sistema: o sistema de originação envia os dados de um cliente (POST /decidir)
    e recebe de volta {decisao, limite, parcela, motivo, versões}. Por dentro, a API:
        1. valida a entrada (todas as variáveis, números);
        2. calcula p_mau com o modelo CHAMPION do MLflow;
        3. aplica a política (src/politica.py), a MESMA usada nas simulações em lote;
        4. grava a decisão no log (src/registro_decisoes.py);
        5. responde.

DECISÕES DE DESENHO (úteis para defender)
    - VERSÃO FIXADA NA PARTIDA: a API resolve o alias "champion" para um NÚMERO de versão ao subir e usa esse
      número até ser reiniciada OU até alguém chamar POST /recarregar. Assim, mover o alias no MLflow não troca
      o modelo "no meio do voo": a troca é uma decisão consciente (reiniciar ou recarregar), não um efeito
      colateral. O /recarregar só aceita um champion com as MESMAS variáveis; se mudarem, é preciso reiniciar.
    - ESQUEMA DO PEDIDO VEM DO MODELO: os campos exigidos são os da assinatura do modelo registrado, e não uma
      lista escrita à mão. Modelo novo com variável nova => a API se adapta sem mudar código.
    - FALHAR NA PARTIDA: se a política exige um campo que o modelo não recebe, a API nem sobe. Melhor
      descobrir ao reiniciar do que com o primeiro cliente.
    - `criar_app(...)` é uma FÁBRICA: recebe o modelo pronto. Os testes passam um modelo falso, sem MLflow.

    - UMA API POR MODELO: o mesmo código sobe o CDC (porta 8000) ou a fraude (porta 8001). Qual modelo, diz a
      variável de ambiente MODELO (chave do config/modelos.yaml). Um modelo fora do ar não derruba o outro.

COMO RODAR (servidor MLflow de pé e champion definido)
    PowerShell:  $env:SEGREDO_HASH = "troque-este-segredo"
                 uvicorn api:criar_app_padrao --factory --app-dir src --port 8000                 # CDC (padrão)
                 $env:MODELO = "fraude_solicitacao"
                 uvicorn api:criar_app_padrao --factory --app-dir src --port 8001                 # fraude
    Ou, mais simples (PowerShell):  scripts/iniciar_api.ps1 -Modelo fraude_solicitacao
    Documentação interativa:  http://127.0.0.1:8000/docs  (ou 8001)
"""
import os
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import create_model

from catalogo import modelo as info_modelo
from politica import aplicar_politica, campos_exigidos, carregar_politica, tem_limite
from registro_decisoes import MODELO_LEGADO, gravar_decisao, hash_cliente, iniciar_banco

RAIZ = Path(__file__).resolve().parent.parent
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
CAMINHO_DB = os.getenv("DB_DECISOES", str(RAIZ / "decisoes.db"))
SEGREDO_PADRAO = "segredo-so-para-desenvolvimento"   # em produção: variável de ambiente vinda de um cofre


def calcular_parcela(limite_liberado: float, prazo_meses) -> float | None:
    """Parcela do valor LIBERADO (não do pedido): limite / prazo.

    Simplificação da demo: SEM juros. Na vida real, quem calcula é o motor de precificação, com a taxa do
    produto (tabela Price). Negado ou sem prazo: parcela 0 (ou None se o modelo não recebe o prazo).
    """
    if prazo_meses is None:
        return None
    if limite_liberado <= 0 or prazo_meses <= 0:
        return 0.0
    return round(limite_liberado / prazo_meses, 2)


def criar_app(modelo, features: list, versao_modelo: str, pol: dict,
              caminho_db: str = CAMINHO_DB, segredo: str = SEGREDO_PADRAO,
              nome_modelo: str | None = None, alias: str | None = None) -> FastAPI:
    """Monta a aplicação. `modelo` é qualquer objeto com .predict(DataFrame) -> array (n, 2).

    `nome_modelo` e `alias` só são necessários para o /recarregar (nos testes com modelo falso, ficam None).
    `nome_modelo` também vai para o log de decisões (sem ele, grava como o modelo do CDC, o legado).
    """
    # Falha na partida se a política pedir algo que o modelo não recebe (ver docstring do módulo).
    faltando = campos_exigidos(pol) - set(features)
    if faltando:
        raise RuntimeError(f"A política exige campos que o modelo não recebe: {sorted(faltando)}")

    iniciar_banco(caminho_db)

    # Cria, em tempo de execução, a classe do pedido: id_cliente + uma coluna float para cada feature.
    # (Equivale a escrever uma classe pydantic à mão, mas derivada da assinatura do modelo.)
    Pedido = create_model("Pedido", id_cliente=(str, ...), **{f: (float, ...) for f in features})

    # Modelo e versão ficam JUNTOS numa "gaveta" compartilhada pelas rotas. O /recarregar troca a gaveta
    # inteira de uma vez, então um pedido nunca usa o modelo novo com o número de versão antigo.
    estado = {"atual": (modelo, str(versao_modelo))}

    nome_log = nome_modelo or MODELO_LEGADO
    com_limite = tem_limite(pol)
    app = FastAPI(title=f"Decisão: {pol['politica'].get('nome', nome_log)} (fictício)")

    @app.get("/saude")
    def saude():
        """Diz qual modelo e qual política estão ativos. Útil para conferir após reiniciar ou recarregar."""
        _, versao = estado["atual"]
        return {"status": "ok", "modelo": nome_log, "versao_modelo": versao,
                "politica": pol["politica"].get("nome"), "versao_politica": pol["politica"]["versao"]}

    @app.post("/decidir")
    def decidir(pedido: Pedido):
        modelo_atual, versao_atual = estado["atual"]                # lê a gaveta UMA vez por pedido
        dados = pedido.model_dump()
        id_cliente = dados.pop("id_cliente")
        df = pd.DataFrame([dados])[features].astype("float64")      # ordem e tipo exatamente como no treino

        df["p_mau"] = float(modelo_atual.predict(df[features])[0][1])   # coluna 1 = probabilidade de "mau"
        r = aplicar_politica(df, pol).iloc[0]
        parcela = calcular_parcela(float(r.limite_liberado), dados.get("prazo_meses")) if com_limite else None

        gravar_decisao(caminho_db, modelo=nome_log, id_cliente_hash=hash_cliente(id_cliente, segredo),
                       versao_modelo=versao_atual, versao_politica=pol["politica"]["versao"],
                       entrada=dados, p_mau=df.p_mau.iloc[0], decisao=r.decisao, motivo=r.motivo,
                       limite=r.limite_liberado, parcela=parcela)
        return {"decisao": r.decisao, "motivo": r.motivo,
                "limite_liberado": float(r.limite_liberado) if com_limite else None,   # fraude: não decide valor
                "parcela_liberada": parcela, "modelo": nome_log, "p_mau": round(float(df.p_mau.iloc[0]), 4),
                "versao_modelo": versao_atual, "versao_politica": pol["politica"]["versao"]}

    @app.post("/recarregar")
    def recarregar():
        """Busca o champion atual no MLflow e passa a usá-lo, sem reiniciar a API.

        Só aceita um champion com as mesmas variáveis do atual, porque o formato do pedido foi montado na
        partida. Se as variáveis mudaram, devolve erro 409 e é preciso reiniciar a API.
        Atenção: rota de demonstração, sem autenticação. Em produção, não deixar aberta.
        """
        if not (nome_modelo and alias):
            raise HTTPException(400, "API montada sem nome/alias do modelo: não dá para recarregar.")

        _, versao_antes = estado["atual"]
        versao_nova = str(MlflowClient().get_model_version_by_alias(nome_modelo, alias).version)
        if versao_nova == versao_antes:
            return {"versao_modelo": versao_nova, "trocou": False}

        novo = mlflow.pyfunc.load_model(f"models:/{nome_modelo}/{versao_nova}")
        novas_features = [c["name"] for c in novo.metadata.get_input_schema().to_dict()]
        if set(novas_features) != set(features):
            raise HTTPException(409, "O champion novo usa outras variáveis. Reinicie a API para trocar.")

        estado["atual"] = (novo, versao_nova)                       # troca modelo e versão juntos
        print(f"Champion recarregado: {nome_modelo} v{versao_antes} -> v{versao_nova}")
        return {"versao_anterior": versao_antes, "versao_modelo": versao_nova, "trocou": True}

    return app


def criar_app_padrao() -> FastAPI:
    """Fábrica usada em produção/local: carrega política e champion do MLflow e monta a API.

    Qual modelo: variável de ambiente MODELO (chave do catálogo). Sem ela, o modelo padrão do catálogo (CDC).
    """
    info = info_modelo(os.getenv("MODELO") or None)
    pol = carregar_politica(info["politica"])
    mlflow.set_tracking_uri(MLFLOW_URI)
    nome, alias = pol["modelo"]["nome"], pol["modelo"]["alias"]
    versao = MlflowClient().get_model_version_by_alias(nome, alias).version     # alias -> número, FIXADO aqui
    modelo = mlflow.pyfunc.load_model(f"models:/{nome}/{versao}")
    features = [c["name"] for c in modelo.metadata.get_input_schema().to_dict()]
    print(f"API pronta: [{info['chave']}] {nome} v{versao} (alias '{alias}') | política {pol['politica']['versao']}")
    return criar_app(modelo, features, str(versao), pol, segredo=os.getenv("SEGREDO_HASH", SEGREDO_PADRAO),
                     nome_modelo=nome, alias=alias)