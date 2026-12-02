"""Mostra, na base sintética, o que a política faria com os scores de uma versão do modelo.

PARA QUE SERVE ESTE ARQUIVO
    É a forma mais didática de ver MODELO + POLÍTICA juntos:
      1. carrega uma versão do modelo direto do MLflow Registry;
      2. calcula p_mau para cada contrato da base de teste (safras fora do tempo);
      3. aplica a política do YAML;
      4. mostra quantos foram aprovados, analisados e negados, e o limite médio.
    Mude um corte no YAML, rode de novo, e veja o efeito. É assim que Políticas simula ANTES de propor uma mudança.

COMO RODAR (servidor MLflow de pé, base gerada no repo do modelo)
    python scripts/simular_politica.py 1            # versão 1 do modelo
    python scripts/simular_politica.py 1 --aprovar-ate 0.07   # testa um corte diferente sem editar o YAML
"""
import argparse
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

import sys
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402
from politica import aplicar_politica, carregar_politica, rotulos, tem_limite  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
# A base mora no repositório do MODELO (irmão deste), indicada no catálogo. Em produção viria do data lake.


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("versao", help="versão do modelo no Registry (ex.: 1)")
    ap.add_argument("--aprovar-ate", type=float, help="sobrescreve o corte de aprovação (só nesta simulação)")
    ap.add_argument("--base", default=os.getenv("BASE_CSV"))
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()

    info = info_modelo(args.modelo)
    args.base = args.base or str(info["base_csv"])
    pol = carregar_politica(info["politica"])
    if args.aprovar_ate is not None:
        pol["cortes"]["aprovar_ate"] = args.aprovar_ate            # só na memória; o arquivo não muda

    mlflow.set_tracking_uri(MLFLOW_URI)
    nome = pol["modelo"]["nome"]
    modelo = mlflow.pyfunc.load_model(f"models:/{nome}/{args.versao}")

    # Nomes das colunas que o modelo espera vêm da ASSINATURA registrada (não de uma lista no código).
    features = [c["name"] for c in modelo.metadata.get_input_schema().to_dict()]

    base = pd.read_csv(args.base)
    base = base[base.safra >= "2025-10"].reset_index(drop=True)     # só as safras de teste (fora do tempo)
    saida = np.asarray(modelo.predict(base[features].astype("float64")))
    base["p_mau"] = saida[:, 1]                                      # coluna 1 = probabilidade de ser mau

    res = aplicar_politica(base, pol)

    print(f"\nPolítica {pol['politica']['versao']} | modelo {nome} v{args.versao} | {len(base)} contratos")
    print(f"Cortes: aprovar até {pol['cortes']['aprovar_ate']} | analisar até {pol['cortes']['analisar_ate']}\n")
    print((res.decisao.value_counts(normalize=True) * 100).round(1).to_string())
    r = rotulos(pol)
    if tem_limite(pol):
        aprovados = res[res.decisao == r["aprovado"]]
        print(f"\nLimite médio dos aprovados: R$ {aprovados.limite_liberado.mean():,.0f}")
    alvo = info.get("alvo")
    if alvo in base:      # a base sintética sabe o desfecho: taxa do evento em cada decisão
        print(f"\nTaxa de {alvo} por decisão:")
        print((base.groupby(res.decisao)[alvo].mean() * 100).round(2).to_string())
    print(f"\nBarrados por regra eliminatória ({r['negado_regra']}):")
    print(res[res.decisao == r["negado_regra"]].motivo.value_counts().to_string() or "(nenhum)")


if __name__ == "__main__":
    main()
