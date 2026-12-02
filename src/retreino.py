"""Decide se está na hora de RETREINAR o modelo. Só decide; quem executa é scripts/rotina_retreino.py.

PARA QUE SERVE ESTE ARQUIVO
    O monitoramento detecta o problema e o alerta avisa, mas alguém precisa decidir "então vamos treinar uma
    versão nova?". Esta função aplica as regras do YAML (seção `retreino`) e devolve a decisão COM O MOTIVO.
    É uma função pura (não lê MLflow nem arquivo): recebe os fatos e devolve a decisão, por isso é fácil de testar.

O QUE ELA NÃO FAZ
    Não promove nada. Retreinar gera só uma CANDIDATA. Virar champion continua exigindo o gate e um aprovador
    nomeado (scripts/promover.py).

ORDEM DAS REGRAS
    1. retreino desligado no YAML          -> não retreina.
    2. há candidata esperando decisão       -> BLOQUEIA (não empilhar candidatas).
    3. retreinou há pouco tempo             -> BLOQUEIA (intervalo mínimo), mesmo com alerta de ação.
    4. algum gatilho disparou               -> retreina, listando todos os motivos.
    5. nenhum gatilho                       -> não retreina.
"""


def decidir_retreino(cfg: dict, status_desempenho: str | None, idade_modelo_dias: float | None,
                     dias_desde_ultimo_retreino: float | None, candidata_pendente: bool) -> dict:
    """Devolve {"retreinar": bool, "motivos": [str], "bloqueio": str | None}.

    status_desempenho         : status geral da fase B (ok/atencao/acao/insuficiente) ou None se não há desfechos.
    idade_modelo_dias         : há quantos dias o champion foi registrado (None se não se sabe).
    dias_desde_ultimo_retreino: há quantos dias houve o último retreino AUTOMÁTICO (None se nunca houve).
    candidata_pendente        : já existe candidata aprovada no gate aguardando decisão de uma pessoa?
    """
    c = cfg.get("retreino", {})
    if not c.get("ativo", False):
        return {"retreinar": False, "motivos": [], "bloqueio": "retreino desligado no YAML"}

    # Proteções primeiro: valem mesmo quando há gatilho.
    if c.get("uma_candidata_pendente_por_vez", True) and candidata_pendente:
        return {"retreinar": False, "motivos": [], "bloqueio": "já existe candidata aguardando decisão"}
    intervalo = c.get("intervalo_minimo_dias", 0)
    if dias_desde_ultimo_retreino is not None and dias_desde_ultimo_retreino < intervalo:
        return {"retreinar": False, "motivos": [],
                "bloqueio": f"último retreino há {dias_desde_ultimo_retreino:.0f} dias (mínimo {intervalo})"}

    # Gatilhos.
    g = c.get("gatilhos", {})
    motivos = []
    if status_desempenho is not None and status_desempenho in g.get("desempenho_real_em", []):
        motivos.append(f"desempenho real em '{status_desempenho}'")
    limite_idade = g.get("idade_maxima_dias")
    if limite_idade is not None and idade_modelo_dias is not None and idade_modelo_dias >= limite_idade:
        motivos.append(f"champion com {idade_modelo_dias:.0f} dias (máximo {limite_idade})")

    return {"retreinar": bool(motivos), "motivos": motivos, "bloqueio": None}
