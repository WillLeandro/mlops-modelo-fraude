"""Gera a REFERÊNCIA do monitoramento para uma versão do modelo.

PARA QUE SERVE ESTE ARQUIVO
    PSI/CSI comparam "hoje" contra "o que era normal". O "normal" é a carteira em que o modelo foi
    construído (safras de TREINO da ficha), pontuada por ESTA versão do modelo e passada pela política.
    Este script monta essa tabela e a salva em referencia/<modelo>/referencia_v<versao>.csv.

    Cada versão de modelo tem a sua referência: ao promover um modelo novo, gera-se a referência dele
    (em produção isso faria parte do pipeline de promoção).

COMO RODAR (MLflow de pé)
    python scripts/gerar_referencia.py                                  # champion do modelo padrão (CDC)
    python scripts/gerar_referencia.py 2                                # versão específica
    python scripts/gerar_referencia.py --modelo fraude_solicitacao      # champion do modelo de fraude
"""
import argparse
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402
from politica import aplicar_politica, carregar_politica  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("versao", nargs="?", help="versão do modelo (padrão: a que hoje é champion)")
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()

    info = info_modelo(args.modelo)
    pol = carregar_politica(info["politica"])
    nome, alias = info["nome_registro"], info["alias"]
    base = Path(os.getenv("BASE_CSV") or info["base_csv"])
    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()
    if not args.versao:
        try:
            args.versao = cli.get_model_version_by_alias(nome, alias).version
        except Exception:
            print(f"{nome} ainda nao tem '{alias}'. Promova uma versao primeiro "
                  f"(scripts/promover.py <versao> \"<aprovador>\" --modelo {info['chave']}) ou informe a versao.")
            sys.exit(1)
    versao = str(args.versao)

    # Períodos de treino vêm da FICHA daquela versão (a mesma que o gate lê).
    mv = cli.get_model_version(nome, versao)
    ficha = yaml.safe_load(open(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="ficha_modelo.yaml"),
                                encoding="utf-8"))
    ini, fim = ficha["dados"]["safras_treino"]["de"], ficha["dados"]["safras_treino"]["ate"]

    modelo = mlflow.pyfunc.load_model(f"models:/{nome}/{versao}")
    features = [c["name"] for c in modelo.metadata.get_input_schema().to_dict()]

    df = pd.read_csv(base)
    df = df[(df.safra >= ini) & (df.safra <= fim)].reset_index(drop=True)
    ref = df[features].astype("float64").copy()
    ref["p_mau"] = np.asarray(modelo.predict(ref[features]))[:, 1]
    ref = pd.concat([ref, aplicar_politica(ref, pol)[["decisao", "limite_liberado"]]], axis=1)

    destino = RAIZ / "referencia" / info["chave"] / f"referencia_v{versao}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(destino, index=False)
    print(f"Referencia de {nome} v{versao} salva em {destino.relative_to(RAIZ)} ({len(ref)} linhas, safras {ini} a {fim})")


if __name__ == "__main__":
    main()
