"""ROLLBACK DE MODELO: devolve o alias champion para uma versão anterior JÁ APROVADA, com registro de quem fez.

PARA QUE SERVE ESTE ARQUIVO
    Se o champion atual dá problema (alerta de monitoramento, erro de negócio), a saída rápida é voltar para
    uma versão que já passou no gate. Como o alias é só um apontador, o rollback é MOVER O APONTADOR, sem
    retreinar nada. Este script faz isso com duas travas:
        1) só aceita versão com tag gate_testes=aprovado (não se volta para uma versão que nunca foi aprovada);
        2) exige o nome de quem decidiu e grava tags de auditoria (rollback_por, rollback_em, rollback_de).
    Depois é preciso REINICIAR a API (ela fixa a versão na partida).

COMO RODAR
    python scripts/reverter_champion.py 1 "Seu Nome" "motivo do rollback"
    python scripts/reverter_champion.py 1 "Seu Nome" "motivo do rollback" --modelo fraude_solicitacao
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")


def main() -> int:
    ap = argparse.ArgumentParser(description="Volta o champion para uma versão já aprovada pelo gate.")
    ap.add_argument("versao")
    ap.add_argument("quem")
    ap.add_argument("motivo")
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()
    destino, quem, motivo = args.versao, args.quem.strip(), args.motivo.strip()
    if len(quem) < 3 or len(motivo) < 5:
        print('Uso: python scripts/reverter_champion.py <versao> "<seu nome>" "<motivo>" [--modelo <chave>]')
        return 2

    info = info_modelo(args.modelo)
    nome, alias = info["nome_registro"], info["alias"]
    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()

    atual = cli.get_model_version_by_alias(nome, alias).version
    if destino == atual:
        print(f"A v{destino} ja e o '{alias}'. Nada a fazer.")
        return 0
    if cli.get_model_version(nome, destino).tags.get("gate_testes") != "aprovado":
        print(f"RECUSADO: a v{destino} nunca foi aprovada pelo gate. Rollback so vale para versoes aprovadas.")
        return 1

    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Auditoria fica na versão que VOLTA a valer e na que SAIU.
    for chave, valor in {"rollback_por": quem, "rollback_em": agora, "rollback_de": atual, "rollback_motivo": motivo}.items():
        cli.set_model_version_tag(nome, destino, chave, valor)
    cli.set_model_version_tag(nome, atual, "retirada_por_rollback_em", agora)
    cli.set_registered_model_alias(nome, alias, destino)
    print(f"ROLLBACK feito por {quem} em {nome}: '{alias}' saiu da v{atual} e voltou para a v{destino}.")
    print("Reinicie a API para ela usar a versao restaurada (e gere a referencia dessa versao se ainda nao existe).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
