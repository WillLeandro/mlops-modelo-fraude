"""Orquestração com Dagster: roda o monitoramento sozinho, em horário definido, com histórico de execuções.

PARA QUE SERVE ESTE ARQUIVO
    Até aqui, quem roda `scripts/monitorar.py` é uma pessoa. Em produção, ninguém lembra de rodar todo dia.
    O Dagster (orquestrador) cuida de: DISPARAR no horário, REGISTRAR cada execução (deu certo? quando? quanto
    tempo?), MOSTRAR falhas e permitir reexecutar. Ele NÃO calcula nada: só chama o script que já existe.

VOCABULÁRIO
    op        = um passo (aqui: "rodar o monitor").
    job       = uma sequência de ops que roda junta.
    schedule  = regra de horário que dispara um job (cron).
    Definitions = o "pacote" que o Dagster lê para saber quais jobs e schedules existem.

DECISÕES
    - O op chama o script por SUBPROCESSO (como uma pessoa rodaria no terminal). Assim o script continua sendo
      usável sozinho e o Dagster não precisa conhecer os detalhes dele.
    - O schedule nasce DESLIGADO (STOPPED): ligar uma rotina automática é decisão consciente, feita na tela.
    - Se o script falhar, o op falha COM o final da saída do script na mensagem, para diagnosticar sem abrir log.

COMO RODAR
    pip install -r requirements-orquestracao.txt
    dagster dev -m orquestracao.definicoes        # abre http://127.0.0.1:3000
    Na tela: Jobs -> monitorar_cdc_energia -> Launchpad -> Launch Run. Em Automation, ligue o schedule se quiser.

NA AWS (equivalentes): MWAA (Airflow gerenciado) ou Step Functions para o job; EventBridge para o horário.
"""
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dagster import (DefaultScheduleStatus, Definitions, Failure, ScheduleDefinition, job, op)

RAIZ = Path(__file__).resolve().parent.parent


def _rodar_script(context, script: str, prefixo_linha_final: str) -> str:
    """Roda um script de scripts/ como subprocesso e devolve a linha final (a que começa com o prefixo)."""
    # Forçamos UTF-8: no Windows o console usa outra codificação e o Dagster não consegue ler a saída.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    argumentos = []
    if script == "monitorar.py":                             # o monitor nomeia o relatório pelo horário da execução
        argumentos = ["--rotulo", datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")]
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / script), *argumentos],
                       cwd=RAIZ, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    saida = (r.stdout or "") + (r.stderr or "")
    context.log.info(saida)                                  # a saída completa fica no log da execução
    if r.returncode != 0:
        raise Failure(description=f"{script} falhou (código {r.returncode}). Final da saída:\n{saida[-1500:]}")
    linha = next((l for l in reversed(saida.splitlines()) if l.startswith(prefixo_linha_final)), f"{prefixo_linha_final} desconhecido")
    context.log.info(linha)
    return linha


@op
def rodar_monitoramento(context) -> str:
    """Executa scripts/monitorar.py e devolve a linha final 'Status: ...'."""
    return _rodar_script(context, "monitorar.py", "Status:")


@op
def rodar_rotina_retreino(context) -> str:
    """Executa scripts/rotina_retreino.py: decide e, se for o caso, treina e avalia uma CANDIDATA (não promove)."""
    return _rodar_script(context, "rotina_retreino.py", "Retreino:")


@job
def monitorar_cdc_energia():
    rodar_monitoramento()


@job
def retreinar_cdc_energia():
    rodar_rotina_retreino()


# De hora em hora, das 8h às 18h, de segunda a sexta (fuso de São Paulo). Nasce desligado.
agendamento = ScheduleDefinition(
    job=monitorar_cdc_energia,
    cron_schedule="0 8-18 * * 1-5",
    execution_timezone="America/Sao_Paulo",
    default_status=DefaultScheduleStatus.STOPPED,
)

# Retreino: uma checagem por dia útil, de manhã. A regra do YAML decide se realmente treina (intervalo mínimo, etc.).
agendamento_retreino = ScheduleDefinition(
    job=retreinar_cdc_energia,
    cron_schedule="30 6 * * 1-5",
    execution_timezone="America/Sao_Paulo",
    default_status=DefaultScheduleStatus.STOPPED,
)

defs = Definitions(jobs=[monitorar_cdc_energia, retreinar_cdc_energia], schedules=[agendamento, agendamento_retreino])
