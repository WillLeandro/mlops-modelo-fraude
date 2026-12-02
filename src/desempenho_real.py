"""Fase B do monitoramento: o modelo ainda ACERTA? Compara as métricas REAIS com as esperadas.

PARA QUE SERVE ESTE ARQUIVO
    PSI/CSI (src/monitoramento.py) dizem que a carteira MUDOU. Só o DESFECHO (quem virou inadimplente de fato)
    diz se o modelo continua separando bons de maus. Este módulo cruza as decisões da API com os desfechos
    pelo hash do cliente, mede as métricas e compara cada uma com o valor que a versão teve no treino
    (fora do tempo, métrica *_oot gravada no MLflow).

QUAIS MÉTRICAS? QUEM ESCOLHE É O YAML
    Nem todo produto se avalia só pelo AUC. O YAML (desempenho_real.metricas) lista quais métricas valem para o
    produto e o limite de piora de cada uma. O catálogo abaixo (METRICAS) diz como calcular cada uma. Para
    usar uma métrica nova: acrescente uma linha no catálogo (função, nome da métrica no MLflow e se "maior é
    melhor") e liste-a no YAML. O treino precisa ter gravado a métrica esperada com aquele nome no MLflow.

LIMITAÇÃO DIDÁTICA
    Aqui os desfechos são SIMULADOS (o enviar_pedidos.py grava o que a base sintética já sabia). Em produção,
    eles chegam meses depois, de um sistema de cobrança, com a mesma chave (hash do cliente).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def ks(y, p) -> float:
    """KS: maior distância entre as curvas acumuladas de maus e bons."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p")
    maus, bons = (d.y == 1).sum(), (d.y == 0).sum()
    return float(np.max(np.abs(np.cumsum(d.y == 1) / maus - np.cumsum(d.y == 0) / bons)))


# Catálogo de métricas conhecidas.
#   funcao          : como calcular (y = desfecho 0/1, p = p_mau previsto)
#   esperado_mlflow : nome da métrica que o TREINO gravou no MLflow (o "valor esperado")
#   melhor          : "maior" (AUC, KS) ou "menor" (Brier). Define o que é PIORA.
METRICAS = {
    "auc":   {"funcao": lambda y, p: float(roc_auc_score(y, p)),      "esperado_mlflow": "auc_oot",   "melhor": "maior"},
    "ks":    {"funcao": ks,                                           "esperado_mlflow": "ks_oot",    "melhor": "maior"},
    "brier": {"funcao": lambda y, p: float(brier_score_loss(y, p)),   "esperado_mlflow": "brier_oot", "melhor": "menor"},
}

ORDEM_STATUS = {"ok": 0, "atencao": 1, "acao": 2}


def metricas_configuradas(cfg: dict) -> list[dict]:
    """Lista de métricas a acompanhar, lida do YAML. Cada item: nome, piora_atencao, piora_acao.

    COMPATIBILIDADE: YAMLs antigos só tinham queda_auc_atencao/queda_auc_acao. Sem a lista `metricas`,
    usamos só o AUC com esses valores, e nada quebra.
    """
    c = cfg["desempenho_real"]
    if "metricas" in c:
        lista = c["metricas"]
    else:
        lista = [{"nome": "auc", "piora_atencao": c["queda_auc_atencao"], "piora_acao": c["queda_auc_acao"]}]
    for m in lista:
        if m["nome"] not in METRICAS:
            raise ValueError(f"Métrica '{m['nome']}' desconhecida. Opções: {sorted(METRICAS)}")
    return lista


def esperadas_do_mlflow(metricas_do_run: dict, cfg: dict) -> dict:
    """Pega, nas métricas do run de treino, o valor esperado de cada métrica configurada."""
    esperadas = {}
    for m in metricas_configuradas(cfg):
        chave = METRICAS[m["nome"]]["esperado_mlflow"]
        if chave not in metricas_do_run:
            raise ValueError(f"O treino não gravou '{chave}' no MLflow, necessária para a métrica '{m['nome']}'.")
        esperadas[m["nome"]] = metricas_do_run[chave]
    return esperadas


def avaliar_metricas(decisoes: pd.DataFrame, desfechos: pd.DataFrame, esperadas: dict, cfg: dict) -> dict:
    """decisoes: id_cliente_hash, p_mau. desfechos: id_cliente_hash, inadimplente (0/1). esperadas: {metrica: valor}.

    Devolve {"n_desfechos", "status", "metricas": {nome: {real, esperado, piora, status}}}.
    O status geral é o PIOR dos status individuais (se uma métrica pede ação, o geral pede ação).
    """
    c = cfg["desempenho_real"]
    junto = decisoes.merge(desfechos, on="id_cliente_hash", how="inner")
    n = len(junto)
    # Sem os dois tipos de cliente (bons e maus) as métricas nem existem; com poucos, oscilam demais.
    if n < c["minimo_desfechos"] or junto.inadimplente.nunique() < 2:
        return {"n_desfechos": n, "status": "insuficiente", "metricas": {}}

    resultado = {}
    for m in metricas_configuradas(cfg):
        info = METRICAS[m["nome"]]
        real = info["funcao"](junto.inadimplente, junto.p_mau)
        esperado = esperadas[m["nome"]]
        # PIORA é sempre positiva quando o modelo ficou pior, qualquer que seja o sentido da métrica.
        piora = (esperado - real) if info["melhor"] == "maior" else (real - esperado)
        status = "acao" if piora >= m["piora_acao"] else ("atencao" if piora >= m["piora_atencao"] else "ok")
        resultado[m["nome"]] = {"real": real, "esperado": esperado, "piora": piora, "status": status}

    geral = max((r["status"] for r in resultado.values()), key=lambda s: ORDEM_STATUS[s])
    return {"n_desfechos": n, "status": geral, "metricas": resultado}
