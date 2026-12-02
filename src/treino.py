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
    python src/treino.py                 # treina, avalia e registra (variante "base")
    python src/treino.py --sem-mlflow    # só treina e mostra as métricas (para estudar, sem registrar nada)

VARIANTES (experimentos): cada uma vira UMA nova versão no MLflow, para comparar na plataforma
    python src/treino.py --variante logit_regularizado      # uma variante de variantes.yaml
    python src/treino.py --todas-variantes                  # todas, menos a "base" (já registrada como v1)
    python src/treino.py --todas-variantes --sem-mlflow     # só compara as métricas no terminal
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import tempfile

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_FICHA = RAIZ / "ficha_modelo.yaml"
CAMINHO_BASE = RAIZ / "data" / "base_fraude.csv"
CAMINHO_VARIANTES = RAIZ / "variantes.yaml"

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


def carregar_variantes(caminho: Path = CAMINHO_VARIANTES) -> dict:
    """Lê as variantes (experimentos). Sem o arquivo, existe só a "base"."""
    if not Path(caminho).exists():
        return {"base": {"descricao": "Regressão logística com as variáveis da ficha", "algoritmo": "logit", "C": 1.0}}
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f)["variantes"]


def ficha_da_variante(ficha: dict, var: dict) -> dict:
    """A ficha com SÓ as variáveis que a variante usa. É esta ficha que vai anexada à versão no MLflow,
    porque o Gate confere se a assinatura do modelo bate com a ficha DAQUELA versão."""
    nomes = [f["nome"] for f in ficha["features"]]
    desconhecidas = (set(var.get("remover", [])) | set(var.get("manter", []))) - set(nomes)
    assert not desconhecidas, f"variante cita variáveis que não estão na ficha: {sorted(desconhecidas)}"
    if var.get("manter"):
        usadas = [n for n in nomes if n in var["manter"]]
    else:
        usadas = [n for n in nomes if n not in var.get("remover", [])]
    return {**ficha, "features": [f for f in ficha["features"] if f["nome"] in usadas]}


def montar_modelo(var: dict | None = None) -> Pipeline:
    """Cria o modelo (ainda não treinado), conforme a variante (sem variante = regressão logística padrão).

    Pipeline = uma esteira de passos. O primeiro padroniza as variáveis (tira a média, divide pelo desvio) para
    que renda (milhares) e score (centenas) fiquem na mesma escala; o segundo é a regressão logística.
    Vantagem do Pipeline: quem usar o modelo depois passa dados BRUTOS e a padronização acontece sozinha,
    com os mesmos números do treino. Sem isso, a API teria que reproduzir a padronização à mão.
    """
    var = var or {"algoritmo": "logit", "C": 1.0}
    if var["algoritmo"] == "gradient_boosting":
        # Árvores não precisam de padronização, mas o Pipeline fica igual: quem usa o modelo não vê diferença.
        return Pipeline([("arvores", GradientBoostingClassifier(
            n_estimators=var.get("n_estimators", 100), max_depth=var.get("max_depth", 3),
            learning_rate=var.get("learning_rate", 0.1), random_state=42))])
    if var["algoritmo"] != "logit":
        raise ValueError(f"algoritmo desconhecido: {var['algoritmo']} (use logit ou gradient_boosting)")
    return Pipeline([
        ("padroniza", StandardScaler()),
        ("logit", LogisticRegression(C=var.get("C", 1.0), max_iter=1000)),
    ])


def hiperparametros(var: dict) -> dict:
    """Os números escolhidos na variante, para gravar como parâmetros no MLflow."""
    return {k: v for k, v in var.items() if k not in ("descricao", "algoritmo", "remover", "manter")}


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
    ap.add_argument("--variante", default="base", help="nome de uma variante de variantes.yaml (padrão: base)")
    ap.add_argument("--todas-variantes", action="store_true", help="treina todas as variantes, menos a base")
    args = ap.parse_args()

    variantes = carregar_variantes()
    nomes = [n for n in variantes if n != "base"] if args.todas_variantes else [args.variante]
    for nome in nomes:
        if nome not in variantes:
            raise SystemExit(f"Variante '{nome}' não existe. Opções: {', '.join(variantes)}")
    resumo = [treinar(nome, variantes[nome], args.sem_mlflow) for nome in nomes]
    if len(resumo) > 1:
        print("\n=== Resumo das variantes (fora do tempo) ===")
        print(pd.DataFrame(resumo).to_string(index=False))


def treinar(nome_variante: str, var: dict, sem_mlflow: bool = False) -> dict:
    """Treina UMA variante, mostra as métricas e (se não for --sem-mlflow) registra uma nova versão."""
    print(f"\n##### Variante: {nome_variante} | {var.get('descricao', '')}")

    # 1) FICHA: de onde vêm as variáveis e os períodos. Nada fica "chumbado" aqui no código.
    #    A variante pode tirar variáveis: a ficha que segue para o MLflow já sai com a lista certa.
    ficha = ficha_da_variante(carregar_ficha(), var)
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
    modelo = montar_modelo(var)
    modelo.fit(X_treino, y_treino)

    # 4) AVALIAÇÃO
    metricas = avaliar(modelo, X_treino, y_treino, X_teste, y_teste)
    if "logit" in modelo.named_steps:     # regressão: coeficiente com sinal (direção do risco)
        pesos = dict(zip(features, modelo.named_steps["logit"].coef_[0].round(4).tolist()))
        titulo_pesos = "Coeficientes padronizados (sinal = direcao do risco)"
    else:                                 # árvores: importância (quanto a variável ajudou), sem sinal
        pesos = dict(zip(features, modelo.named_steps["arvores"].feature_importances_.round(4).tolist()))
        titulo_pesos = "Importancia das variaveis (arvores: sem sinal de direcao)"

    print("\n=== Metricas (periodo de teste fora do tempo) ===")
    for nome, valor in metricas.items():
        print(f"{nome:28s} {valor:.4f}")
    print(f"\n=== {titulo_pesos} ===")
    for nome, valor in sorted(pesos.items(), key=lambda kv: -abs(kv[1])):
        print(f"{nome:24s} {valor:+.3f}")
    resumo = {"variante": nome_variante, "n_variaveis": len(features), "auc_treino": round(metricas["auc_treino"], 4),
              "auc_oot": round(metricas["auc_oot"], 4), "ks_oot": round(metricas["ks_oot"], 4),
              "sobreajuste": round(metricas["auc_treino"] - metricas["auc_oot"], 4)}

    if sem_mlflow:
        print("\n(--sem-mlflow: nada foi registrado)")
        return resumo

    # 5) REGISTRO no MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(NOME_EXPERIMENTO)     # "experimento" = pasta que agrupa as execuções (runs)
    with mlflow.start_run(run_name=f"treino_{nome_variante}"):
        # Parâmetros: o que foi escolhido. Métricas: o que foi medido. Ambos ficam pesquisáveis na tela.
        mlflow.log_params({
            "variante": nome_variante,
            "algoritmo": ("LogisticRegression + StandardScaler" if var["algoritmo"] == "logit"
                          else "GradientBoostingClassifier"),
            "n_variaveis": len(features),
            "variaveis_fora": ", ".join(f["nome"] for f in carregar_ficha()["features"]
                                        if f["nome"] not in features) or "nenhuma",
            **hiperparametros(var),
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
            "variante": nome_variante,
            "variante_descricao": var.get("descricao", ""),
        })

        # Artefatos: arquivos anexados ao run. A FICHA vai junto: o gate da plataforma vai lê-la daqui.
        #    Variante com menos variáveis: anexamos a ficha DELA (mesmo nome de arquivo, que é o que o Gate procura).
        with tempfile.TemporaryDirectory() as tmp:
            caminho_ficha = Path(tmp) / "ficha_modelo.yaml"
            caminho_ficha.write_text(yaml.safe_dump(ficha, allow_unicode=True, sort_keys=False), encoding="utf-8")
            mlflow.log_artifact(str(caminho_ficha))
        mlflow.log_dict(pesos, "coeficientes.json" if "logit" in modelo.named_steps else "importancias.json")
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
            # O MLflow salva o modelo num formato seguro (skops) que só aceita tipos conhecidos. As árvores usam um
            # tipo interno do scikit-learn (Tree) que precisa ser liberado de forma explícita. É seguro aqui porque
            # o arquivo foi criado por nós, neste treino. Nunca libere tipos de um modelo de origem desconhecida.
            **({"skops_trusted_types": ["sklearn.tree._tree.Tree"]} if "arvores" in modelo.named_steps else {}),
        )

    print(f"\nRegistrado em {MLFLOW_URI} como '{nome_registro}' (variante {nome_variante}). Abra a tela do MLflow, aba Models.")
    print("Lembrete: registrar NAO e promover. Quem promove e o gate (etapa 3).")
    return resumo


if __name__ == "__main__":
    main()
