"""Rotina de retreino: monitora, decide, treina uma CANDIDATA, avalia e avisa. NUNCA promove.

PARA QUE SERVE ESTE ARQUIVO
    É o que o orquestrador (Dagster) chama de tempos em tempos. Em ordem:
      1. mede o desempenho real do champion (se houver desfechos);
      2. levanta os fatos: idade do champion, último retreino automático, candidata pendente;
      3. pergunta à regra (src/retreino.py + YAML) se deve retreinar;
      4. se sim: roda o treino da Modelagem, marca a nova versão como CANDIDATA, avalia (gate + comparação +
         simulação) e AVISA o time. Se não: diz por quê e termina.
    A candidata nasce com tags (origem=retreino_automatico, motivo, data). O alias champion NÃO muda. Quem decide
    é uma pessoa, com scripts/promover.py.

COMO RODAR (MLflow de pé)
    python scripts/rotina_retreino.py                 # decide e, se for o caso, treina a candidata
    python scripts/rotina_retreino.py --so-decidir    # só mostra a decisão e os fatos, sem treinar nada

CÓDIGO DA MODELAGEM
    O treino mora no repositório da Modelagem (irmão deste). Caminho padrão: ../mlops-modelo-cdc.
    Em produção, o job usaria uma versão FIXA desse código (tag ou commit), anotada na candidata.
    LIMITAÇÃO DIDÁTICA: a base sintética é estática, então a candidata sai igual ao champion. Em produção o treino
    receberia uma janela de dados com desfecho já maduro.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from alertas import emitir_alerta  # noqa: E402
from desempenho_real import avaliar_metricas, esperadas_do_mlflow  # noqa: E402
from registro_decisoes import ler_decisoes  # noqa: E402
from retreino import decidir_retreino  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
CAMINHO_DB = os.getenv("DB_DECISOES", str(RAIZ / "decisoes.db"))
REPO_MODELO = Path(os.getenv("MODELO_REPO", str(RAIZ.parent / "mlops-modelo-cdc")))
DESFECHOS = Path(os.getenv("DESFECHOS_CSV", str(RAIZ / "desfechos.csv")))
MS_POR_DIA = 86_400_000


def dias_desde(timestamp_ms: int) -> float:
    return (datetime.now(timezone.utc).timestamp() * 1000 - timestamp_ms) / MS_POR_DIA


def status_do_champion(cli, nome, versao, cfg) -> str | None:
    """Status geral da fase B para o champion, ou None se não há decisões/desfechos para avaliar."""
    log = ler_decisoes(CAMINHO_DB, modelo=nome)            # o log tem vários modelos: só o deste
    if log.empty or not DESFECHOS.exists():
        return None
    decisoes = log[log.versao_modelo == str(versao)][["id_cliente_hash", "p_mau"]]
    if decisoes.empty:
        return None
    run = cli.get_run(cli.get_model_version(nome, str(versao)).run_id)
    esperadas = esperadas_do_mlflow(run.data.metrics, cfg)
    return avaliar_metricas(decisoes, pd.read_csv(DESFECHOS), esperadas, cfg)["status"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-decidir", action="store_true", help="mostra a decisão sem treinar nada")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(RAIZ / "config" / "monitoramento_cdc_energia.yaml", encoding="utf-8"))
    pol = yaml.safe_load(open(RAIZ / "config" / "politica_cdc_energia.yaml", encoding="utf-8"))
    nome, alias = pol["modelo"]["nome"], pol["modelo"]["alias"]
    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()

    # 1) Fatos sobre o champion e sobre retreinos anteriores.
    champion = cli.get_model_version_by_alias(nome, alias)
    versoes = cli.search_model_versions(f"name='{nome}'")
    automaticas = [v for v in versoes if v.tags.get("origem") == "retreino_automatico"]
    ultimo = max((v.creation_timestamp for v in automaticas), default=None)
    # Pendente = candidata que PASSOU na avaliação e ainda não foi promovida/reprovada por uma pessoa.
    pendente = any(v.tags.get("gate_avaliacao") == "passou" and "gate_testes" not in v.tags for v in automaticas)
    status = status_do_champion(cli, nome, champion.version, cfg)
    idade = dias_desde(champion.creation_timestamp)

    d = decidir_retreino(cfg, status, idade, dias_desde(ultimo) if ultimo else None, pendente)
    print(f"Champion v{champion.version} | desempenho real: {status or 'sem dados'} | idade: {idade:.0f} dias | "
          f"candidata pendente: {'sim' if pendente else 'nao'}")

    if not d["retreinar"]:
        motivo = d["bloqueio"] or "nenhum gatilho disparou"
        print(f"Retreino: nao ({motivo})")
        return 0
    motivos = "; ".join(d["motivos"])
    print(f"Gatilho: {motivos}")
    if args.so_decidir:
        print("Retreino: sim (--so-decidir: nada foi treinado)")
        return 0

    # 2) Treino (código da Modelagem). A nova versão é a de maior número depois do treino.
    antes = max(int(v.version) for v in versoes)
    env = {**os.environ, "MLFLOW_URI": MLFLOW_URI, "PYTHONUTF8": "1"}
    t = subprocess.run([sys.executable, str(REPO_MODELO / "src" / "treino.py")], cwd=REPO_MODELO, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if t.returncode != 0:
        emitir_alerta("retreino", "acao", f"Treino automático FALHOU: {(t.stdout + t.stderr)[-300:]}", champion.version, modelo=nome)
        print("Retreino: falhou (ver alertas.log)")
        return 1
    nova = str(max(int(v.version) for v in cli.search_model_versions(f"name='{nome}'")))
    if int(nova) <= antes:
        emitir_alerta("retreino", "acao", "Treino terminou mas nenhuma versão nova foi registrada.", champion.version, modelo=nome)
        print("Retreino: falhou (sem versão nova)")
        return 1

    # 3) Marca como candidata (rastro: de onde veio e por quê).
    for chave, valor in {"origem": "retreino_automatico", "retreino_motivo": motivos,
                         "retreino_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "champion_na_epoca": champion.version}.items():
        cli.set_model_version_tag(nome, nova, chave, valor)

    # 4) Avalia (gate + comparação + simulação) e avisa.
    a = subprocess.run([sys.executable, str(RAIZ / "scripts" / "avaliar_candidata.py"), nova], cwd=RAIZ, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(a.stdout)
    resultado = cli.get_model_version(nome, nova).tags.get("gate_avaliacao", "indisponivel")
    emitir_alerta("retreino", "info",
                  f"Candidata v{nova} criada ({motivos}). Gate: {resultado}. Relatorio: relatorios/candidata_v{nova}.md. "
                  f"Decisao humana pendente (promover.py).", nova, modelo=nome)
    print(f"Retreino: sim | candidata v{nova} | gate: {resultado}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
