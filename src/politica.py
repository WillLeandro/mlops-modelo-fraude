"""Motor de política de crédito: transforma `p_mau` em DECISÃO e LIMITE, seguindo um arquivo YAML.

PARA QUE SERVE ESTE ARQUIVO
    O modelo diz "este cliente tem 8% de chance de ficar inadimplente". Este motor responde "e então? aprovo,
    mando para análise ou nego? quanto libero?". As REGRAS estão no YAML (config/politica_cdc_energia.yaml);
    este arquivo só sabe LER e APLICAR regras.

    Mantê-lo separado do modelo e da API é intencional:
      - a API online chama `aplicar_politica` para um cliente;
      - simulações em lote chamam a MESMA função para milhares de clientes;
      - assim, o que você simula é exatamente o que acontece em produção (há um teste de paridade na etapa 5).

COMO USAR (exemplo)
    pol = carregar_politica("config/politica_cdc_energia.yaml")
    resultado = aplicar_politica(df_com_p_mau_e_variaveis, pol)
    resultado.decisao, resultado.motivo, resultado.limite_liberado

UM MOTOR, VÁRIAS POLÍTICAS (catálogo de modelos)
    O mesmo motor serve o CDC (aprovado / análise / negado) e a fraude (seguir / revisar / bloquear):
      - `rotulos` (opcional no YAML) dá o nome de cada decisão. Sem ele, valem os nomes do CDC.
      - `limite` (opcional) só existe em produto que libera valor. Sem ele, limite_liberado = 0.
"""
import operator

import numpy as np
import pandas as pd
import yaml

# Tradução do texto do YAML (">=") para a função de Python que faz a comparação.
# Assim o YAML pode dizer ">=" e o código não precisa de uma cadeia de if/else.
OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "==": operator.eq}

# Nomes padrão das quatro decisões (os do CDC). Uma política pode renomear com a seção `rotulos`.
ROTULOS_PADRAO = {"aprovado": "aprovado", "analise": "analise", "negado_score": "negado_score",
                  "negado_regra": "negado_regra"}


def rotulos(pol: dict) -> dict:
    """Nome de cada decisão nesta política. rotulos(pol)["aprovado"] = a decisão "boa" (aprovado, seguir...)."""
    return {**ROTULOS_PADRAO, **(pol.get("rotulos") or {})}


def tem_limite(pol: dict) -> bool:
    """A política calcula limite? (CDC sim; fraude não)."""
    return bool(pol.get("limite"))


def carregar_politica(caminho) -> dict:
    """Lê o YAML e VALIDA. Uma política inválida deve falhar AQUI, na leitura, e não no meio de uma decisão."""
    with open(caminho, encoding="utf-8") as f:
        pol = yaml.safe_load(f)
    validar_politica(pol)
    return pol


def validar_politica(pol: dict) -> None:
    """Confere se a política faz sentido. Erros de digitação no YAML são comuns; é melhor pegá-los cedo."""
    c = pol["cortes"]
    assert 0 < c["aprovar_ate"] < c["analisar_ate"] < 1, "cortes devem obedecer 0 < aprovar < analisar < 1"
    for regra in pol.get("regras_eliminatorias") or []:
        assert regra["operador"] in OPS, f"operador inválido na regra '{regra['nome']}': {regra['operador']}"
    nomes = list(rotulos(pol).values())
    assert len(set(nomes)) == len(nomes), f"os rótulos das decisões precisam ser diferentes entre si: {nomes}"
    assert set(rotulos(pol)) == set(ROTULOS_PADRAO), f"rotulos só aceita as chaves {sorted(ROTULOS_PADRAO)}"
    if tem_limite(pol):
        limites = [faixa["ate_p_mau"] for faixa in pol["limite"]["faixas"]]
        assert limites == sorted(limites), "as faixas de limite devem estar em ordem crescente de ate_p_mau"
        assert pol["limite"]["teto_produto"] > 0, "teto do produto deve ser positivo"


def campos_exigidos(pol: dict) -> set:
    """Quais colunas de entrada a política precisa além do score (usadas nas regras e no limite).

    A API usa isto na partida: se a política exige um campo que o modelo não recebe, ela se recusa a subir.
    Melhor falhar na partida do que descobrir com o primeiro cliente real.
    """
    campos = {"valor_solicitado", "renda_mil"} if tem_limite(pol) else set()   # usados pelo cálculo do limite
    campos |= {r["campo"] for r in pol.get("regras_eliminatorias") or []}
    return campos


def aplicar_politica(df: pd.DataFrame, pol: dict, coluna_score: str = "p_mau") -> pd.DataFrame:
    """Aplica a política a TODAS as linhas de `df` de uma vez (vetorizado: rápido para milhares de clientes).

    Devolve um DataFrame com o mesmo índice e três colunas: decisao, motivo, limite_liberado.
    """
    p = df[coluna_score].to_numpy(dtype=float)
    cortes = pol["cortes"]
    r = rotulos(pol)

    # 1) Decisão pelo score. np.select(condições, resultados, default) pega, para cada linha, o resultado da
    #    PRIMEIRA condição verdadeira. Se nenhuma for, usa o default.
    decisao = np.select([p <= cortes["aprovar_ate"], p <= cortes["analisar_ate"]],
                        [r["aprovado"], r["analise"]], default=r["negado_score"])
    motivo = np.select([decisao == r["aprovado"], decisao == r["analise"]],
                       ["dentro_do_corte", "faixa_de_analise"], default="acima_do_corte")

    # 2) Regras eliminatórias: sobrescrevem o score. `ja_negado` garante que a PRIMEIRA regra que bate
    #    fica com o motivo (as seguintes não sobrescrevem).
    ja_negado = np.zeros(len(df), dtype=bool)
    for regra in pol.get("regras_eliminatorias") or []:
        bate = OPS[regra["operador"]](df[regra["campo"]].to_numpy(dtype=float), regra["valor"]) & ~ja_negado
        decisao = np.where(bate, r["negado_regra"], decisao)
        motivo = np.where(bate, regra["nome"], motivo)
        ja_negado |= bate

    # 3) Limite: só faz sentido para quem foi aprovado. Escolhemos o múltiplo da renda pela faixa de risco.
    #    Política sem limite (ex.: fraude): limite 0 para todos, o valor é decidido por outro modelo depois.
    if not tem_limite(pol):
        return pd.DataFrame({"decisao": decisao, "motivo": motivo, "limite_liberado": np.zeros(len(df))},
                            index=df.index)
    faixas = pol["limite"]["faixas"]
    multiplo = np.select([p <= f["ate_p_mau"] for f in faixas],
                         [f["multiplo_renda"] for f in faixas],
                         default=faixas[-1]["multiplo_renda"])
    # O limite é o MENOR de três valores: o que o cliente pediu, o que a renda comporta e o teto do produto.
    limite = np.minimum.reduce([
        df["valor_solicitado"].to_numpy(dtype=float),
        df["renda_mil"].to_numpy(dtype=float) * 1000 * multiplo,
        np.full(len(df), float(pol["limite"]["teto_produto"])),
    ])
    limite = np.where(decisao == r["aprovado"], np.round(limite, -1), 0.0)   # quem não foi aprovado: limite 0

    return pd.DataFrame({"decisao": decisao, "motivo": motivo, "limite_liberado": limite}, index=df.index)
