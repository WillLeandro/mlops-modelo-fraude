"""Promove uma versão do modelo a CHAMPION, mas só se o gate aprovar E uma pessoa assinar.

PARA QUE SERVE ESTE ARQUIVO
    Registrar uma versão no MLflow NÃO a coloca em produção. Produção usa a versão apontada pelo alias
    "champion". Este script é o único caminho previsto para mover esse alias:

        1) roda o gate (pytest gate/) contra a versão candidata;
        2) se REPROVAR: grava a tag "gate_testes=reprovado" e termina com erro (nada muda em produção);
        3) se APROVAR: exige o nome do aprovador, grava as tags de auditoria e move o alias "champion".

    As TAGS ficam na própria versão do modelo e respondem depois: quem aprovou, quando, qual versão foi
    substituída e com qual versão do gate. É a trilha de auditoria do MODELO.

COMO RODAR
    python scripts/promover.py 1 "Nome do Aprovador"                               # modelo padrão (CDC)
    python scripts/promover.py 1 "Nome do Aprovador" --modelo fraude_solicitacao   # outro modelo do catálogo
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402
from gate_runner import (acrescentar_descricao, anexar_texto_ao_run, base_existe, rodar_gate,  # noqa: E402
                         testes_que_falharam)

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")


def main() -> int:
    ap = argparse.ArgumentParser(description="Roda o gate e, se passar, promove a versão a champion.")
    ap.add_argument("versao")
    ap.add_argument("aprovador")
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()
    versao, aprovador = args.versao, args.aprovador.strip()
    if len(aprovador) < 3:
        print("Uso: python scripts/promover.py <versao> \"<nome do aprovador>\" [--modelo <chave>]")
        return 2

    info = info_modelo(args.modelo)
    cfg = yaml.safe_load(open(info["gate"], encoding="utf-8"))
    nome, alias = info["nome_registro"], info["alias"]

    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()

    # A versão precisa existir. Sem isso o erro aparece só no meio do gate, longo e confuso.
    existentes = sorted(int(v.version) for v in cli.search_model_versions(f"name='{nome}'"))
    if int(versao) not in existentes:
        print(f"A versao {versao} nao existe para '{nome}'. Versoes existentes: {', '.join(map(str, existentes)) or 'nenhuma'}.")
        print("Dica: se esperava uma candidata de retreino, a rotina pode ter decidido NAO retreinar (veja a ultima linha 'Retreino:').")
        return 2

    # A base de teste precisa existir. Sem ela o gate nem roda, e isso NÃO é culpa da versão: não grava reprovação.
    ok, caminho_base = base_existe(info["chave"])
    if not ok:
        print(f"Nao achei a base de teste do modelo em: {caminho_base}")
        print("Confira se o repositorio do modelo esta na mesma pasta que a plataforma e se a base foi gerada "
              "(python src/gerar_base.py). Nada foi gravado no MLflow.")
        return 2

    # 1) Roda o gate (o mesmo código que avaliar_candidata.py usa).
    print(f"Rodando o gate para {nome} v{versao} ...")
    passou, saida = rodar_gate(versao, MLFLOW_URI, info["chave"])
    print(saida[-2500:])
    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 2) Reprovado: deixa registro e para.
    if not passou:
        cli.set_model_version_tag(nome, versao, "gate_testes", "reprovado")
        cli.set_model_version_tag(nome, versao, "gate_executado_em", agora)
        # O MOTIVO da reprovação também fica no MLflow: nomes dos testes na tag, saída completa anexada ao run.
        falhas = testes_que_falharam(saida)
        cli.set_model_version_tag(nome, versao, "gate_falhou_em", ", ".join(falhas)[:500] or "ver saida do gate")
        anexar_texto_ao_run(cli, nome, versao, saida, f"gate_reprovado_{agora[:19].replace(':', '')}.txt", "gate")
        acrescentar_descricao(cli, nome, versao, f"Reprovada no gate em {agora}. Testes que falharam: "
                                                 f"{', '.join(falhas) or 'ver saida do gate'}. "
                                                 f"Saida completa anexada ao run (pasta gate).")
        print(f"Testes que falharam: {', '.join(falhas) or '-'}")
        print(f"REPROVADO: v{versao} NAO foi promovida. O champion atual continua valendo.")
        return 1

    # 3) Aprovado: grava a auditoria ANTES de mover o alias.
    try:
        anterior = cli.get_model_version_by_alias(nome, alias).version
    except Exception:
        anterior = "nenhuma (primeira promocao)"
    for chave, valor in {"gate_testes": "aprovado", "aprovado_por": aprovador, "substituiu_versao": anterior,
                         "gate_versao": cfg["gate"]["versao"], "gate_executado_em": agora}.items():
        cli.set_model_version_tag(nome, versao, chave, valor)
    cli.set_registered_model_alias(nome, alias, versao)
    acrescentar_descricao(cli, nome, versao, f"Promovida a {alias} por {aprovador} em {agora}. Substituiu: {anterior}. "
                                             f"Gate {cfg['gate']['versao']} passou.")
    print(f"APROVADO por {aprovador}: v{versao} e o novo '{alias}' (substituiu: {anterior}).")
    print("A API so passa a usar esta versao quando for REINICIADA ou RECARREGADA (decisao de producao consciente).")
    print(f"Lembrete: gere a referencia do monitoramento: python scripts/gerar_referencia.py {versao} --modelo {info['chave']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
