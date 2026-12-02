"""Catálogo de modelos: o "índice" da plataforma. Diz quais modelos existem e onde estão os arquivos de cada um.

PARA QUE SERVE ESTE ARQUIVO
    A plataforma governa MAIS DE UM modelo (CDC Energia, Fraude...). Cada um tem a sua política, o seu gate, o seu
    monitoramento e a sua API. Em vez de cada script ter o caminho do CDC escrito no código, todos perguntam aqui:

        info = modelo("fraude_solicitacao")
        info["politica"], info["gate"], info["nome_registro"], info["api_url"] ...

    A lista de modelos fica em config/modelos.yaml. Modelo novo = nova entrada lá, sem mexer em código.

CHAVE x NOME NO MLFLOW
    - chave (ex.: "fraude_solicitacao"): o apelido do modelo DENTRO da plataforma (arquivos, pastas, tela).
    - nome_registro (ex.: "modelo_fraude_solicitacao"): o nome no MLflow Registry, lido da política do modelo.
    O log de decisões grava o nome_registro (é ele que identifica o modelo em qualquer sistema).
"""
import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_CATALOGO = Path(os.getenv("CATALOGO_MODELOS", str(RAIZ / "config" / "modelos.yaml")))
PASTA_REFERENCIA = RAIZ / "referencia"

# Antes do catálogo, a plataforma só tinha o CDC. Decisões e alertas gravados naquela época não dizem o modelo:
# ao ler, eles são atribuídos a este nome (o passado não é reescrito no banco).
MODELO_LEGADO = "modelo_score_cdc_energia"


def carregar_catalogo(caminho=None) -> dict:
    with open(caminho or CAMINHO_CATALOGO, encoding="utf-8") as f:
        cat = yaml.safe_load(f)
    assert cat.get("modelos"), "o catálogo precisa listar pelo menos um modelo em 'modelos'"
    assert cat.get("padrao") in cat["modelos"], "'padrao' precisa ser uma das chaves de 'modelos'"
    return cat


def chaves(caminho=None) -> list:
    """Chaves de todos os modelos, na ordem do arquivo."""
    return list(carregar_catalogo(caminho)["modelos"])


def chave_padrao(caminho=None) -> str:
    return carregar_catalogo(caminho)["padrao"]


def modelo(chave: str | None = None, caminho=None) -> dict:
    """Tudo o que a plataforma precisa saber de um modelo, com caminhos ABSOLUTOS.

    Sem chave, usa o modelo padrão do catálogo (assim os comandos antigos, sem --modelo, continuam valendo).
    """
    cat = carregar_catalogo(caminho)
    chave = chave or cat["padrao"]
    if chave not in cat["modelos"]:
        raise KeyError(f"Modelo '{chave}' não está no catálogo. Opções: {', '.join(cat['modelos'])}")
    m = dict(cat["modelos"][chave])
    info = {"chave": chave, **m}
    for campo in ("politica", "gate", "monitoramento", "base_csv"):
        if m.get(campo):
            info[campo] = (RAIZ / m[campo]).resolve()
    with open(info["politica"], encoding="utf-8") as f:
        pol = yaml.safe_load(f)
    info["nome_registro"], info["alias"] = pol["modelo"]["nome"], pol["modelo"]["alias"]
    info["textos"] = {"risco": "Probabilidade do evento", "evento": "evento", "taxa_positiva": "Taxa de aprovação",
                      "positivos": "aprovados", "publico_ruim": "público pior", **(m.get("textos") or {})}
    return info


def chave_do_registro(nome_registro: str, caminho=None) -> str | None:
    """Caminho inverso: dado o nome no MLflow, qual é a chave no catálogo (ou None)."""
    for chave in chaves(caminho):
        if modelo(chave, caminho)["nome_registro"] == nome_registro:
            return chave
    return None


def caminho_referencia(chave: str, versao: str) -> Path:
    """Referência do monitoramento: uma por MODELO e por VERSÃO -> referencia/<chave>/referencia_v<N>.csv.

    Compatibilidade: antes do catálogo a referência do CDC ficava em referencia/referencia_v<N>.csv. Se o
    arquivo novo não existe e o antigo existe (só para o modelo legado), usa o antigo.
    """
    novo = PASTA_REFERENCIA / chave / f"referencia_v{versao}.csv"
    antigo = PASTA_REFERENCIA / f"referencia_v{versao}.csv"
    if not novo.exists() and antigo.exists() and modelo(chave)["nome_registro"] == MODELO_LEGADO:
        return antigo
    return novo
