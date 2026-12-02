"""Gera uma base SINTÉTICA de solicitações de crédito, marcando quais eram FRAUDE.

PARA QUE SERVE ESTE ARQUIVO
    Em produção, a base viria de uma consulta ao data lake (Athena): uma linha por solicitação, com as informações
    conhecidas NA HORA do pedido e a marca de quem foi confirmado como fraude depois (pela área de Prevenção a
    Fraudes). Como aqui não podemos usar dados reais, este script FABRICA uma base com a mesma forma.

POR QUE SINTÉTICA É ÚTIL (e não só uma limitação)
    Nós escrevemos a regra que gera a fraude (veja `risco_verdadeiro`). Logo, sabemos qual relação o modelo
    deveria aprender. Isso permite conferir se o modelo e os testes de bom senso fazem sentido.

COMO RODAR
    python src/gerar_base.py
    Cria data/base_fraude.csv (a pasta data/ é ignorada pelo Git).

TERMOS
    safra  = o mês em que a solicitação aconteceu (ex.: "2025-03"). Serve para separar treino e teste NO TEMPO.
    fraude = 1 quando a solicitação foi confirmada como fraude (veja a definição na ficha do modelo).

DIFERENÇA PARA O MODELO DE INADIMPLÊNCIA
    Fraude é um evento RARO (perto de 2% das solicitações, contra ~7% de inadimplência no CDC). E os sinais são
    outros: comportamento na hora do pedido (dispositivo novo, várias tentativas, madrugada) pesa mais que a renda.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Caminhos relativos ao REPOSITÓRIO (não ao diretório em que você abriu o terminal).
RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_BASE = RAIZ / "data" / "base_fraude.csv"


def gerar_base(n: int = 30000, semente: int = 42) -> pd.DataFrame:
    """Devolve um DataFrame com `n` solicitações fictícias.

    `semente` fixa o gerador aleatório: a mesma semente gera SEMPRE a mesma base (reprodutibilidade).
    """
    rng = np.random.default_rng(semente)

    df = pd.DataFrame({"id_solicitacao": [f"S{i:06d}" for i in range(n)]})
    safras = pd.period_range("2025-01", "2025-12", freq="M").astype(str)
    df["safra"] = rng.choice(safras, n)

    # ---- Quem é o cliente (cadastro e bureau) ----
    df["idade"] = np.clip(rng.normal(40, 12, n), 18, 80).astype(int)
    df["renda_mil"] = np.clip(rng.lognormal(np.log(2.4), 0.5, n), 1.0, 15.0).round(2)
    df["meses_titular_conta"] = np.clip(rng.exponential(60, n), 0, 300).astype(int)   # conta de energia
    df["score_externo"] = np.clip(rng.normal(580, 130, n), 100, 1000).astype(int)

    # ---- O pedido ----
    df["valor_solicitado"] = np.clip(df["renda_mil"] * 1000 * rng.uniform(0.2, 1.5, n), 300, 6000).round(-1)
    df["valor_sobre_renda"] = (df["valor_solicitado"] / (df["renda_mil"] * 1000)).round(3)

    # ---- Como o pedido chegou (sinais de comportamento, conhecidos NA HORA) ----
    df["dias_desde_troca_telefone"] = np.clip(rng.exponential(400, n), 0, 3000).astype(int)
    df["tentativas_24h"] = rng.poisson(0.3, n)                          # pedidos do mesmo CPF nas últimas 24 h
    df["dispositivo_novo"] = (rng.random(n) < 0.15).astype(int)         # 1 = aparelho nunca visto para esse CPF
    df["divergencia_endereco"] = (rng.random(n) < 0.08).astype(int)     # 1 = endereço informado ≠ da conta de energia
    df["solicitacao_madrugada"] = (rng.random(n) < 0.07).astype(int)    # 1 = pedido entre 0h e 5h

    # ---- A "verdade" escondida ----
    # Logit: positivo = mais chance de fraude. Comportamento na hora do pedido pesa mais que renda.
    risco_verdadeiro = (-4.05
                        + 1.2 * df["dispositivo_novo"]
                        + 1.0 * df["divergencia_endereco"]
                        + 0.55 * df["tentativas_24h"]
                        + 0.9 * df["solicitacao_madrugada"]
                        - 0.004 * np.minimum(df["dias_desde_troca_telefone"], 365)
                        - 0.008 * np.minimum(df["meses_titular_conta"], 120)
                        - 0.002 * (df["score_externo"] - 580)
                        + 0.6 * df["valor_sobre_renda"]
                        + rng.normal(0, 0.4, n))
    prob_fraude = 1 / (1 + np.exp(-risco_verdadeiro))

    df["fraude"] = (rng.random(n) < prob_fraude).astype(int)
    return df


def main() -> None:
    df = gerar_base()
    CAMINHO_BASE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CAMINHO_BASE, index=False)

    print(f"Base gerada em {CAMINHO_BASE}")
    print(f"{len(df)} solicitações | taxa de fraude geral: {df.fraude.mean():.2%}")
    print("Taxa de fraude por safra (deve ficar estável, ao redor da geral):")
    print(df.groupby("safra").fraude.mean().round(4).to_string())


if __name__ == "__main__":
    main()
