"""Treina o modelo de FRAUDE na solicitação de crédito e o REGISTRA no MLflow.

PARA QUE SERVE ESTE ARQUIVO
    É a "linha de montagem" do Time de Modelagem, a MESMA do modelo de inadimplência (mlops-modelo-cdc):
    só mudam a base, o nome do experimento e a ficha. Ele faz, em ordem:
      1. lê a ficha do modelo (quais variáveis, quais períodos);
      2. lê a base e separa treino e teste NO TEMPO;
      3. treina o modelo;
      4. mede a qualidade no período de teste;
      5. registra tudo no MLflow: parâmetros, métricas, o modelo, a ficha e a versão do código.

    O que sai daqui é uma NOVA VERSÃO do modelo no MLflow Registry. Registrar NÃO coloca o modelo em produção:
    quem decide isso é o gate da plataforma (etapa 3).

COMO RODAR (com o servidor MLflow de pé e a base já gerada)
    python src/treino.py                 # treina, avalia e registra
    python src/treino.py --sem-mlflow    # só treina e mostra as métricas (para estudar, sem registrar nada)
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_FICHA = RAIZ / "ficha_modelo.yaml"
CAMINHO_BASE = RAIZ / "data" / "base_fraude.csv"

# Endereço do servidor MLflow. Vem de uma variável de ambiente (para o CI e a produção apontarem para outro
# servidor SEM mexer no código). O valor depois de os.getenv é o padrão local.
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
NOME_EXPERIMENTO = "treino_fraude_solicitacao"


# --------------------------------------------------------------------------------------------------
# Funções pequenas e testáveis (veja tests/). Cada uma faz UMA coisa.
# --------------------------------------------------------------------------------------------------
def carregar_ficha(caminho: Path = CAMINHO_FICHA) -> dict:
    """Lê o YAML da ficha. A ficha é a FONTE ÚNICA de verdade sobre variáveis e períodos."""
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dividir_fora_do_tempo(df: pd.DataFrame, safras_treino: dict, safras_teste: dict):
    """Separa treino e teste por SAFRA (tempo), não por sorteio.

    Por que não sortear? Na vida real, o modelo é treinado com o passado e usado no futuro. Se misturássemos
    meses no treino e no teste, o modelo "espiaria o futuro" e a métrica ficaria otimista demais.
    Strings no formato AAAA-MM comparam corretamente em ordem alfabética, por isso `between` funciona.
    """
    treino = df[df["safra"].between(safras_treino["de"], safras_treino["ate"])]
    teste = df[df["safra"].between(safras_teste["de"], safras_teste["ate"])]
    return treino, teste


def calcular_ks(y_real, p_mau) -> float:
    """KS = maior distância entre a curva dos maus e a dos bons: o quanto o score SEPARA os dois grupos.
    Vem da curva ROC: é o ponto em que (taxa de verdadeiros positivos - taxa de falsos positivos) é máxima.
    """
    fpr, tpr, _ = roc_curve(y_real, p_mau)
    return float(np.max(tpr - fpr))


def montar_modelo() -> Pipeline:
    """Cria o modelo (ainda não treinado).

    Pipeline = uma esteira de passos. O primeiro padroniza as variáveis (tira a média, divide pelo desvio) para
    que renda (milhares) e score (centenas) fiquem na mesma escala; o segundo é a regressão logística.
    Vantagem do Pipeline: quem usar o modelo depois passa dados BRUTOS e a padronização acontece sozinha,
    com os mesmos números do treino. Sem isso, a API teria que reproduzir a padronização à mão.
    """
    return Pipeline([
        ("padroniza", StandardScaler()),
        ("logit", LogisticRegression(C=1.0, max_iter=1000)),
    ])


def avaliar(modelo, X_treino, y_treino, X_teste, y_teste) -> dict:
    """Calcula as métricas. As que terminam em _oot são do período de teste fora do tempo (out-of-time).

    Os NOMES são os mesmos do modelo de inadimplência (taxa_mau_*), de propósito: a plataforma (Gate e tela)
    lê essas chaves para qualquer modelo. Aqui, "mau" quer dizer "evento" = fraude.
    """
    p_treino = modelo.predict_proba(X_treino)[:, 1]    # coluna 1 = probabilidade do evento (fraude)
    p_teste = modelo.predict_proba(X_teste)[:, 1]
    auc_teste = roc_auc_score(y_teste, p_teste)
    return {
        "auc_treino": roc_auc_score(y_treino, p_treino),   # se for MUITO maior que a do teste: sobreajuste
        "auc_oot": auc_teste,                              # AUC: 0,5 = chute; 1,0 = perfeito
        "gini_oot": 2 * auc_teste - 1,                     # Gini é só o AUC reescalado (0 a 1)
        "ks_oot": calcular_ks(y_teste, p_teste),
        "brier_oot": brier_score_loss(y_teste, p_teste),   # erro quadrático das probabilidades: menor é melhor
        "taxa_mau_prevista_oot": float(p_teste.mean()),    # prevista x observada = o modelo está calibrado?
        "taxa_mau_observada_oot": float(y_teste.mean()),
    }


def versao_do_codigo() -> str:
    """Devolve o identificador (hash) do commit atual do Git, ou 'desconhecido' se não houver Git.

    Gravar isso no registro do modelo liga cada versão ao CÓDIGO exato que a gerou. É o que permite, meses
    depois, responder: "de qual código saiu a versão 7?".
    """
    try:
        saida = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True, check=True)
        return saida.stdout.strip()
    except Exception:
        return "desconhecido"


# --------------------------------------------------------------------------------------------------
# O fluxo principal
# --------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-mlflow", action="store_true", help="só treina e mostra métricas; não registra nada")
    args = ap.parse_args()

    # 1) FICHA: de onde vêm as variáveis e os períodos. Nada fica "chumbado" aqui no código.
    ficha = carregar_ficha()
    features = [f["nome"] for f in ficha["features"]]
    alvo = ficha["dados"]["alvo"]
    nome_registro = ficha["modelo"]["nome_registro"]

    # 2) BASE e divisão fora do tempo
    df = pd.read_csv(CAMINHO_BASE)
    treino, teste = dividir_fora_do_tempo(df, ficha["dados"]["safras_treino"], ficha["dados"]["safras_teste_fora_do_tempo"])

    # Tudo como float64: o MLflow guarda no registro o TIPO de cada coluna (a "assinatura"). Se o treino usar
    # inteiros e a API enviar decimais, ele recusa. Padronizar para float64 evita esse atrito.
    X_treino, y_treino = treino[features].astype("float64"), treino[alvo]
    X_teste, y_teste = teste[features].astype("float64"), teste[alvo]

    # 3) TREINO
    modelo = montar_modelo()
    modelo.fit(X_treino, y_treino)

    # 4) AVALIAÇÃO
    metricas = avaliar(modelo, X_treino, y_treino, X_teste, y_teste)
    coeficientes = dict(zip(features, modelo.named_steps["logit"].coef_[0].round(4).tolist()))

    print("\n=== Metricas (periodo de teste fora do tempo) ===")
    for nome, valor in metricas.items():
        print(f"{nome:28s} {valor:.4f}")
    print("\n=== Coeficientes padronizados (sinal = direcao do risco) ===")
    for nome, valor in sorted(coeficientes.items(), key=lambda kv: -abs(kv[1])):
        print(f"{nome:24s} {valor:+.3f}")

    if args.sem_mlflow:
        print("\n(--sem-mlflow: nada foi registrado)")
        return

    # 5) REGISTRO no MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(NOME_EXPERIMENTO)     # "experimento" = pasta que agrupa as execuções (runs)
    with mlflow.start_run(run_name="treino_logit"):
        # Parâmetros: o que foi escolhido. Métricas: o que foi medido. Ambos ficam pesquisáveis na tela.
        mlflow.log_params({
            "algoritmo": "LogisticRegression + StandardScaler",
            "definicao_do_evento": ficha["negocio"]["definicao_de_evento"],
            "safras_treino": f"{ficha['dados']['safras_treino']['de']}..{ficha['dados']['safras_treino']['ate']}",
            "safras_teste_oot": f"{ficha['dados']['safras_teste_fora_do_tempo']['de']}..{ficha['dados']['safras_teste_fora_do_tempo']['ate']}",
            "n_treino": len(treino),
            "n_teste": len(teste),
        })
        mlflow.log_metrics(metricas)

        # Tags: rótulos livres. Ligam a versão ao código (git) e à ficha.
        mlflow.set_tags({
            "codigo_git_sha": versao_do_codigo(),
            "ficha_versao": ficha["ficha"]["versao_da_ficha"],
            "responsavel": ficha["ficha"]["responsavel"],
            "dono_do_negocio": ficha["ficha"]["dono_do_negocio"],
        })

        # Artefatos: arquivos anexados ao run. A FICHA vai junto: o gate da plataforma vai lê-la daqui.
        mlflow.log_artifact(str(CAMINHO_FICHA))
        mlflow.log_dict(coeficientes, "coeficientes.json")
        mlflow.log_text(json.dumps(features, indent=2), "features.json")

        # Assinatura = o "contrato de tipos" do modelo: nomes e tipos das colunas de entrada e da saída.
        # A API da etapa 5 gera o formato de entrada a partir dela.
        assinatura = infer_signature(X_treino.head(50), modelo.predict_proba(X_treino.head(50)))

        mlflow.sklearn.log_model(
            modelo,
            name="modelo",
            signature=assinatura,
            input_example=X_treino.head(3),
            pyfunc_predict_fn="predict_proba",     # ao carregar, "predict" devolve as 2 colunas [p_legitima, p_fraude]
            registered_model_name=nome_registro,   # cria (ou incrementa) a versão no Registry
        )

    print(f"\nRegistrado em {MLFLOW_URI} como '{nome_registro}'. Abra a tela do MLflow, aba Models.")
    print("Lembrete: registrar NAO e promover. Quem promove e o gate (etapa 3).")


if __name__ == "__main__":
    main()
