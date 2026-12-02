"""Alertas: transforma um status ruim do monitoramento em um AVISO que alguém vai ver.

PARA QUE SERVE ESTE ARQUIVO
    Os scripts de monitoramento calculam status (ok / atencao / acao), mas um status só impresso na tela não
    avisa ninguém. Aqui ele vira um alerta em dois lugares:
        1. `alertas.log`: uma linha JSON por alerta (histórico simples e auditável, sempre ativo);
        2. WEBHOOK (opcional): se a variável de ambiente ALERTA_WEBHOOK_URL existir, envia uma mensagem de texto
           para ela. Slack e Teams aceitam esse formato (um POST com {"text": "..."}), então o mesmo código serve.

    Em produção o webhook seria o canal do time (ou e-mail/PagerDuty); na AWS, um alarme do CloudWatch com SNS.

POR QUE FALHAR EM SILÊNCIO NO WEBHOOK
    Se o canal estiver fora do ar, o monitor não pode quebrar por causa disso: o alerta já ficou gravado no
    log e o erro do webhook aparece como aviso.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_LOG = Path(os.getenv("ALERTAS_LOG", str(RAIZ / "alertas.log")))


def deve_alertar(status: str, cfg: dict) -> bool:
    """O status pede alerta? Quem manda é o YAML (alertas.niveis_que_alertam)."""
    return status in cfg.get("alertas", {}).get("niveis_que_alertam", ["acao"])


def emitir_alerta(origem: str, status: str, mensagem: str, versao_modelo: str = "", modelo: str = "") -> dict:
    """Grava o alerta no log e tenta enviar ao webhook. Devolve o registro gravado.

    `modelo` é o nome no MLflow: com vários modelos, o alerta precisa dizer DE QUAL modelo ele é.
    """
    registro = {"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "origem": origem,
                "status": status, "modelo": modelo, "versao_modelo": versao_modelo, "mensagem": mensagem}
    with open(CAMINHO_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    url = os.getenv("ALERTA_WEBHOOK_URL")
    if url:
        texto = f"[{status.upper()}] {origem} ({modelo or 'modelo'} v{versao_modelo}): {mensagem}"
        try:
            httpx.post(url, json={"text": texto}, timeout=5)
        except Exception as erro:                       # canal fora do ar não derruba o monitor
            print(f"AVISO: webhook falhou ({erro}); alerta ficou so no log.")
    return registro
