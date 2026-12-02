"""Demonstração: registra um modelo propositalmente RUIM e mostra o gate barrando.

PARA QUE SERVE ESTE ARQUIVO
    Um gate que nunca reprova não prova nada. Aqui treinamos um modelo com o alvo EMBARALHADO (ele aprende
    ruído) e o registramos como nova versão. Depois você roda `promover.py` nela e vê o gate reprovar.
    É a melhor demonstração para quem pergunta "e se o time de modelagem mandar um modelo ruim?".

COMO RODAR
    python scripts/demo_modelo_ruim.py          # imprime o número da versão criada
    python scripts/promover.py <versao> "Fulano de Tal"   # deve REPROVAR
"""
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
BASE = RAIZ.parent / "mlops-modelo-cdc" / "data" / "base_cdc_energia.csv"
FICHA = RAIZ.parent / "mlops-modelo-cdc" / "ficha_modelo.yaml"


def main() -> None:
    ficha = yaml.safe_load(open(FICHA, encoding="utf-8"))
    feats = [f["nome"] for f in ficha["features"]]
    df = pd.read_csv(BASE)
    treino = df[df.safra <= "2025-09"]
    # O "defeito": embaralhamos o alvo, destruindo a relação entre variáveis e inadimplência.
    y_ruim = treino.inadimplente.sample(frac=1.0, random_state=0).to_numpy()
    X = treino[feats].astype("float64")

    modelo = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))]).fit(X, y_ruim)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("treino_cdc_energia")
    with mlflow.start_run(run_name="demo_modelo_ruim"):
        mlflow.log_artifact(str(FICHA))                        # anexa a ficha, como o treino de verdade faz
        info = mlflow.sklearn.log_model(modelo, name="modelo", signature=infer_signature(X, modelo.predict_proba(X)),
                                        pyfunc_predict_fn="predict_proba",
                                        registered_model_name=ficha["modelo"]["nome_registro"])
    print("versao criada:", info.registered_model_version)


if __name__ == "__main__":
    main()
