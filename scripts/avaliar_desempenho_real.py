"""Fase B: mede o desempenho REAL de uma versão do modelo e alerta se ele piorou.

PARA QUE SERVE ESTE ARQUIVO
    Responde "o champion está pior do que deveria?". Cruza as decisões da API (decisoes.db) com os desfechos
    (desfechos.csv), calcula as métricas listadas no YAML (AUC, KS, Brier... quem escolhe é o produto) e compara
    cada uma com o valor esperado daquela versão (gravado no treino). Se piorar além do limite do YAML, emite
    ALERTA. O resultado também é gravado no MLflow (experimento monitoramento_cdc_energia), para ficar o
    histórico de desempenho real por versão.

COMO RODAR (MLflow de pé; decisões e desfechos já gerados)
    python scripts/enviar_pedidos.py 600 --desfechos
    python scripts/avaliar_desempenho_real.py                 # esperado: Status: ok
    python scripts/enviar_pedidos.py 600 --desfechos --embaralhar
    python scripts/avaliar_desempenho_real.py                 # desempenho despenca: Status: acao + alerta
"""
import argparse
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from alertas import deve_alertar, emitir_alerta  # noqa: E402
from catalogo import modelo as info_modelo  # noqa: E402
from desempenho_real import avaliar_metricas, esperadas_do_mlflow  # noqa: E402
from registro_decisoes import ler_decisoes  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
CAMINHO_DB = os.getenv("DB_DECISOES", str(RAIZ / "decisoes.db"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versao", help="versão do modelo (padrão: a mais recente no log)")
    ap.add_argument("--desfechos", default=str(RAIZ / "desfechos.csv"))
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()

    info = info_modelo(args.modelo)
    cfg = yaml.safe_load(open(info["monitoramento"], encoding="utf-8"))
    nome = info["nome_registro"]

    log = ler_decisoes(CAMINHO_DB, modelo=nome) if Path(CAMINHO_DB).exists() else pd.DataFrame()
    if log.empty or not Path(args.desfechos).exists():
        print("Falta decisoes.db ou desfechos.csv. Rode: python scripts/enviar_pedidos.py 600 --desfechos")
        return 1
    versao = args.versao or str(log.versao_modelo.iloc[-1])
    decisoes = log[log.versao_modelo == versao][["id_cliente_hash", "p_mau"]]
    desfechos = pd.read_csv(args.desfechos)

    # Valores ESPERADOS = o que a versão teve fora do tempo no treino (métricas do run que a gerou).
    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()
    run = cli.get_run(cli.get_model_version(nome, versao).run_id)
    esperadas = esperadas_do_mlflow(run.data.metrics, cfg)

    r = avaliar_metricas(decisoes, desfechos, esperadas, cfg)
    if r["status"] == "insuficiente":
        print(f"Poucos desfechos casados ({r['n_desfechos']} < {cfg['desempenho_real']['minimo_desfechos']}).")
    else:
        for metrica, d in r["metricas"].items():
            print(f"Modelo v{versao} | {metrica}: real {d['real']:.3f} (esperado {d['esperado']:.3f}, "
                  f"piora {d['piora']:+.3f}) -> {d['status']}")
        # Histórico no MLflow: um run por avaliação, com a versão como tag.
        mlflow.set_experiment(f"monitoramento_{info['chave']}")
        with mlflow.start_run(run_name=f"desempenho_real_v{versao}"):
            mlflow.set_tags({"versao_modelo": versao, "status": r["status"]})
            mlflow.log_metric("n_desfechos", r["n_desfechos"])
            for metrica, d in r["metricas"].items():
                mlflow.log_metrics({f"{metrica}_real": d["real"], f"{metrica}_esperado": d["esperado"]})
        if deve_alertar(r["status"], cfg):
            piores = ", ".join(f"{m} {d['real']:.3f} contra {d['esperado']:.3f} esperado"
                               for m, d in r["metricas"].items() if d["status"] == r["status"])
            emitir_alerta("desempenho_real", r["status"], f"Desempenho real abaixo do esperado: {piores}.", versao,
                          modelo=nome)
            print("ALERTA emitido (ver alertas.log).")
    print(f"Status: {r['status']} | {r['n_desfechos']} desfechos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
