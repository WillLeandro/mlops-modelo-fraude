"""Cálculos de monitoramento: PSI do score, CSI das variáveis e indicadores de negócio.

PARA QUE SERVE ESTE ARQUIVO
    Depois que o modelo entra em produção, a pergunta muda de "ele é bom?" (gate) para "ele continua
    adequado?". Sem saber se o cliente de hoje parece com o cliente em que o modelo foi treinado, não dá
    para confiar no score. Este módulo responde isso comparando duas tabelas:
        REFERÊNCIA: carteira de treino, pontuada pelo modelo e pela política.
        ATUAL:      decisões reais gravadas pela API (src/registro_decisoes.py).

O QUE É CADA SIGLA
    PSI (Population Stability Index): quanto a distribuição do SCORE mudou. Sinal de que a carteira mudou.
    CSI (Characteristic Stability Index): o mesmo cálculo, mas para cada VARIÁVEL de entrada. Mostra ONDE
        a carteira mudou (ex.: mais atrasos de fatura).
    Fórmula (igual para os dois):  soma sobre as faixas de (%atual - %ref) * ln(%atual / %ref)

LIMITAÇÃO IMPORTANTE (fase A)
    Aqui só enxergamos ENTRADAS e SCORES. Para saber se o modelo ainda ACERTA (AUC/KS reais) é preciso o
    desfecho (quem virou inadimplente), que só aparece meses depois. Isso é a fase B, não implementada.
"""
import numpy as np
import pandas as pd

EPS = 1e-4   # evita log(0) e divisão por zero quando uma faixa fica vazia


def psi(referencia, atual, faixas: int = 10) -> float:
    """PSI entre duas amostras de uma variável numérica.

    As faixas são definidas pelos QUANTIS DA REFERÊNCIA (decis): cada faixa tem ~10% da referência. Assim
    a pergunta fica "a carteira atual continua dividida em ~10% por faixa?".
    """
    ref = np.asarray(referencia, dtype=float)
    atu = np.asarray(atual, dtype=float)
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, faixas + 1)[1:-1]))   # variáveis discretas podem repetir cortes
    bordas = np.concatenate([[-np.inf], cortes, [np.inf]])
    p_ref = np.histogram(ref, bins=bordas)[0] / len(ref)
    p_atu = np.histogram(atu, bins=bordas)[0] / len(atu)
    p_ref, p_atu = np.clip(p_ref, EPS, None), np.clip(p_atu, EPS, None)
    return float(np.sum((p_atu - p_ref) * np.log(p_atu / p_ref)))


def classificar_psi(valor: float, cfg: dict) -> str:
    if valor >= cfg["psi"]["psi_acao"]:
        return "acao"
    if valor >= cfg["psi"]["psi_atencao"]:
        return "atencao"
    return "ok"


def classificar_variacao(rel: float, cfg: dict) -> str:
    """Classifica a variação RELATIVA (ex.: aprovação caiu 15% em relação à referência)."""
    if abs(rel) >= cfg["negocio"]["variacao_acao"]:
        return "acao"
    if abs(rel) >= cfg["negocio"]["variacao_atencao"]:
        return "atencao"
    return "ok"


def indicadores(df: pd.DataFrame, aprovado: str = "aprovado", com_limite: bool = True) -> dict:
    """Indicadores de negócio de uma carteira já decidida (colunas: decisao, limite_liberado, p_mau).

    `aprovado` é o nome da decisão "boa" na política do modelo ("aprovado" no CDC, "seguir" na fraude).
    `com_limite=False` para produtos sem limite (fraude): o limite médio não entra.
    """
    aprov = df[df.decisao == aprovado]
    ind = {"taxa_aprovacao": float((df.decisao == aprovado).mean())}
    if com_limite:
        ind["limite_medio_aprovados"] = float(aprov.limite_liberado.mean()) if len(aprov) else 0.0
    ind["p_mau_medio_aprovados"] = float(aprov.p_mau.mean()) if len(aprov) else 0.0   # risco que passou
    return ind


def comparar(ref: pd.DataFrame, atual: pd.DataFrame, features: list, cfg: dict,
             aprovado: str = "aprovado", com_limite: bool = True) -> dict:
    """Compara atual x referência e devolve tudo que o relatório precisa, com status por item e geral.

    `ref` e `atual` devem ter as colunas das features + p_mau + decisao + limite_liberado.
    """
    n = len(atual)
    if n < cfg["minimo_decisoes"]:
        return {"status_geral": "insuficiente", "n_decisoes": n, "psi_score": None, "csi": {}, "negocio": {},
                "alertas_acao": 0, "alertas_atencao": 0}

    faixas = cfg["psi"]["faixas"]
    v = psi(ref.p_mau, atual.p_mau, faixas)
    psi_score = {"valor": v, "status": classificar_psi(v, cfg)}

    csi = {}
    for f in features:
        valor = psi(ref[f], atual[f], faixas)
        csi[f] = {"valor": valor, "status": classificar_psi(valor, cfg)}

    i_ref, i_atu = indicadores(ref, aprovado, com_limite), indicadores(atual, aprovado, com_limite)
    negocio = {}
    for nome in i_ref:
        rel = (i_atu[nome] - i_ref[nome]) / i_ref[nome] if i_ref[nome] else 0.0
        negocio[nome] = {"referencia": i_ref[nome], "atual": i_atu[nome], "variacao_relativa": rel,
                         "status": classificar_variacao(rel, cfg)}

    todos = [psi_score["status"]] + [c["status"] for c in csi.values()] + [x["status"] for x in negocio.values()]
    acao, atencao = todos.count("acao"), todos.count("atencao")
    geral = "acao" if acao else ("atencao" if atencao else "ok")
    return {"status_geral": geral, "n_decisoes": n, "psi_score": psi_score, "csi": csi, "negocio": negocio,
            "alertas_acao": acao, "alertas_atencao": atencao}
