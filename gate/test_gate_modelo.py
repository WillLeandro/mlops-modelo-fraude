"""GATE DE PROMOÇÃO: bateria de testes que um modelo candidato precisa passar para virar champion.

PARA QUE SERVE ESTE ARQUIVO
    É a "catraca" entre "o time de modelagem registrou uma versão" e "essa versão pode ser usada para decidir
    crédito de verdade". Ele NÃO treina nada: pega uma versão JÁ registrada no MLflow e a examina.

    Cada função `test_*` é uma verificação independente. Se qualquer uma falhar, o modelo não é promovido.

POR QUE EXISTE UMA PASTA gate/ SEPARADA DE tests/
    - tests/ testa o CÓDIGO da plataforma (rápido, roda no CI a cada push, sem MLflow).
    - gate/ testa um MODELO específico (precisa de MLflow e da base de teste; roda quando há candidato).
    Misturar os dois faria o CI quebrar por "não ter candidato". Por isso o pytest.ini só olha tests/.

UM GATE, VÁRIOS MODELOS
    O código é o mesmo para todos os modelos do catálogo (config/modelos.yaml). O que muda por modelo vem de fora:
      - a RÉGUA (auc mínimo, KS...): config/gate_<modelo>.yaml;
      - as VARIÁVEIS, o SENTIDO esperado e o ALVO (inadimplente, fraude...): da ficha anexada à própria versão.

COMO RODAR (servidor MLflow de pé)
    PowerShell:  $env:VERSAO_CANDIDATA = "1"
                 $env:MODELO = "fraude_solicitacao"      # opcional: sem ele, o modelo padrão (CDC)
                 pytest gate -v
    Normalmente você NÃO roda isto à mão: o script scripts/promover.py roda e, se passar, promove.

O QUE VERIFICA (em ordem de "mais barato" para "mais caro")
    1. Contrato: as colunas da assinatura do modelo são exatamente as da ficha.
    2. Formato: a saída tem 2 colunas (prob. de bom e de mau).
    3. Sanidade: probabilidades entre 0 e 1.
    4. Desempenho: AUC e KS acima do piso (fora do tempo).
    5. Calibração: taxa de mau prevista ~ observada.
    6. Não pior que o champion atual (se existir).
    6b. Sem sobreajuste: AUC no treino x fora do tempo (só se o YAML do gate do modelo pedir).
    7. Sentido de negócio: se pioro uma variável, o risco sobe/desce como a ficha diz?
    8. A política aponta para este modelo.
"""
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
VERSAO = os.getenv("VERSAO_CANDIDATA")
INFO = info_modelo(os.getenv("MODELO") or None)                  # qual modelo do catálogo está sendo julgado
BASE_CSV = os.getenv("BASE_CSV") or str(INFO["base_csv"])

CFG = yaml.safe_load(open(INFO["gate"], encoding="utf-8"))
POL = yaml.safe_load(open(INFO["politica"], encoding="utf-8"))
NOME = POL["modelo"]["nome"]


def ks(y, p):
    """KS: maior distância entre as curvas acumuladas de maus e bons. Quanto maior, melhor separa."""
    d = pd.DataFrame({"y": y, "p": p}).sort_values("p")
    return float(np.max(np.abs(np.cumsum(d.y == 1) / (d.y == 1).sum() - np.cumsum(d.y == 0) / (d.y == 0).sum())))


# ---------------------------------------------------------------------------------------------------
# FIXTURES: preparam o que os testes precisam, UMA vez por execução (scope="module").
# ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cliente():
    if not VERSAO:
        pytest.exit("Defina VERSAO_CANDIDATA (ex.: $env:VERSAO_CANDIDATA='1') para rodar o gate.", returncode=2)
    mlflow.set_tracking_uri(MLFLOW_URI)
    return MlflowClient()


@pytest.fixture(scope="module")
def modelo(cliente):
    return mlflow.pyfunc.load_model(f"models:/{NOME}/{VERSAO}")


@pytest.fixture(scope="module")
def ficha(cliente):
    """Ficha DESTA versão: sai do run que gerou o modelo (a ficha foi anexada lá no treino).

    Por que assim e não de um arquivo fixo? Porque a ficha pode mudar entre versões (nova variável, novo
    período). O gate precisa julgar cada versão pela ficha que ela mesma declarou, e não pela de outra.
    """
    mv = cliente.get_model_version(NOME, VERSAO)
    caminho = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="ficha_modelo.yaml")
    return yaml.safe_load(open(caminho, encoding="utf-8"))


@pytest.fixture(scope="module")
def features(ficha):
    return [f["nome"] for f in ficha["features"]]


@pytest.fixture(scope="module")
def alvo(ficha):
    """Coluna do evento (1 = evento ruim): 'inadimplente' no CDC, 'fraude' no modelo de fraude. Vem da ficha."""
    return ficha.get("dados", {}).get("alvo", "inadimplente")


@pytest.fixture(scope="module")
def base_teste(ficha):
    df = pd.read_csv(BASE_CSV)
    return df[df.safra >= CFG["base_teste"]["safra_minima"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def p_mau(modelo, base_teste, features):
    """Probabilidade de mau para cada contrato de teste. Coluna 1 da saída = classe 'mau'."""
    return np.asarray(modelo.predict(base_teste[features].astype("float64")))[:, 1]


# ---------------------------------------------------------------------------------------------------
# 1-3. CONTRATO E SANIDADE
# ---------------------------------------------------------------------------------------------------
def test_contrato_assinatura_igual_a_ficha(modelo, features):
    """As colunas que o modelo espera são EXATAMENTE as da ficha, na mesma ordem.
    Se não forem, a API montaria uma entrada que o modelo interpreta errado (ou recusa)."""
    da_assinatura = [c["name"] for c in modelo.metadata.get_input_schema().to_dict()]
    assert da_assinatura == features, f"assinatura {da_assinatura} != ficha {features}"


def test_saida_tem_duas_colunas(modelo, base_teste, features):
    saida = np.asarray(modelo.predict(base_teste[features].astype("float64")))
    assert saida.shape == (len(base_teste), 2), f"formato inesperado: {saida.shape}"


def test_probabilidades_validas(p_mau):
    assert np.isfinite(p_mau).all(), "há NaN/inf nas probabilidades"
    assert p_mau.min() >= 0 and p_mau.max() <= 1


# ---------------------------------------------------------------------------------------------------
# 4-5. DESEMPENHO E CALIBRAÇÃO (pisos absolutos, vindos da config da plataforma)
# ---------------------------------------------------------------------------------------------------
def test_auc_acima_do_piso(base_teste, p_mau, alvo):
    auc = roc_auc_score(base_teste[alvo], p_mau)
    assert auc >= CFG["desempenho"]["auc_minimo"], f"AUC {auc:.3f} abaixo do piso"


def test_ks_acima_do_piso(base_teste, p_mau, alvo):
    valor = ks(base_teste[alvo].to_numpy(), p_mau)
    assert valor >= CFG["desempenho"]["ks_minimo"], f"KS {valor:.3f} abaixo do piso"


def test_calibracao_taxa_de_mau(base_teste, p_mau, alvo):
    """Um modelo pode separar bem e ainda assim errar o NÍVEL do risco. Como a política corta em
    probabilidades (6%, 12%), o nível importa: p_mau=0,06 precisa significar ~6% de maus."""
    dif = abs(p_mau.mean() - base_teste[alvo].mean())
    assert dif <= CFG["desempenho"]["diferenca_max_taxa_mau"], f"descalibrado: diferença {dif:.3f}"


# ---------------------------------------------------------------------------------------------------
# 6. NÃO PIOR QUE O CHAMPION ATUAL
# ---------------------------------------------------------------------------------------------------
def test_nao_pior_que_o_champion(cliente, base_teste, features, p_mau, alvo):
    """Se já existe um champion, o candidato não pode ser pior que ele (dentro de uma tolerância).
    Na primeira vez não há champion: o teste é PULADO (skip), e só os pisos valem."""
    try:
        champion = cliente.get_model_version_by_alias(NOME, POL["modelo"]["alias"])
    except Exception:
        pytest.skip("ainda não existe champion: primeira promoção")
    if champion.version == VERSAO:
        pytest.skip("candidato já é o champion")
    m_champ = mlflow.pyfunc.load_model(f"models:/{NOME}/{champion.version}")
    p_champ = np.asarray(m_champ.predict(base_teste[features].astype("float64")))[:, 1]
    auc_novo = roc_auc_score(base_teste[alvo], p_mau)
    auc_champ = roc_auc_score(base_teste[alvo], p_champ)
    tol = CFG["desempenho"]["tolerancia_auc_vs_champion"]
    assert auc_novo >= auc_champ - tol, f"AUC {auc_novo:.3f} pior que o champion v{champion.version} ({auc_champ:.3f})"


# ---------------------------------------------------------------------------------------------------
# 6b. SEM SOBREAJUSTE (opcional por modelo: só roda se o YAML do gate tiver diferenca_max_auc_treino_oot)
# ---------------------------------------------------------------------------------------------------
def test_sem_sobreajuste(cliente):
    """Um modelo que acerta MUITO mais no treino do que fora do tempo "decorou" o treino. Ele pode até ter bom AUC
    hoje, mas tende a degradar mais rápido quando o público muda. Usa as métricas que o PRÓPRIO treino gravou no
    MLflow (auc_treino e auc_oot), então mede exatamente o que o time de modelagem viu."""
    limite = CFG["desempenho"].get("diferenca_max_auc_treino_oot")
    if limite is None:
        pytest.skip("o gate deste modelo não limita o sobreajuste")
    metricas = cliente.get_run(cliente.get_model_version(NOME, VERSAO).run_id).data.metrics
    if not {"auc_treino", "auc_oot"} <= set(metricas):
        pytest.skip("o treino não gravou auc_treino e auc_oot")
    dif = metricas["auc_treino"] - metricas["auc_oot"]
    assert dif <= limite, (f"sobreajuste: AUC {metricas['auc_treino']:.3f} no treino x {metricas['auc_oot']:.3f} "
                           f"fora do tempo (diferença {dif:.3f} > {limite})")


# ---------------------------------------------------------------------------------------------------
# 7. SENTIDO DE NEGÓCIO (o teste mais "humano" do gate)
# ---------------------------------------------------------------------------------------------------
def test_sentido_de_negocio(modelo, base_teste, features, ficha):
    """Para cada variável com sentido esperado na ficha, PIORAMOS o cliente naquela variável (ex.: +2 atrasos)
    e verificamos se o risco médio se move na direção certa. Pega modelos com coeficiente "invertido", que
    podem ter bom AUC por acaso nos dados e se comportar de forma absurda quando a carteira mudar."""
    base_p = np.asarray(modelo.predict(base_teste[features].astype("float64")))[:, 1].mean()
    erros = []
    for f in ficha["features"]:
        if f["sentido_esperado"] == "nenhum":
            continue                                    # variável sem hipótese de direção: nada a checar
        alterada = base_teste[features].astype("float64").copy()
        alterada[f["nome"]] = alterada[f["nome"]] + f["variacao_teste"]
        novo = np.asarray(modelo.predict(alterada))[:, 1].mean()
        subiu = novo > base_p
        esperado_subir = f["sentido_esperado"] == "aumenta"
        if subiu != esperado_subir:
            erros.append(f"{f['nome']}: esperado '{f['sentido_esperado']}' o risco, mas foi de {base_p:.4f} para {novo:.4f}")
    assert not erros, "sentido de negócio violado:\n  " + "\n  ".join(erros)


# ---------------------------------------------------------------------------------------------------
# 8. CONSISTÊNCIA COM A POLÍTICA
# ---------------------------------------------------------------------------------------------------
def test_politica_exige_so_campos_que_o_modelo_recebe(features):
    """A política usa renda, valor solicitado, atrasos etc. Esses campos chegam NA API junto com as features
    do modelo. Aqui garantimos que os campos de REGRA estão entre as features; os de limite (renda e valor)
    também. Se a política passar a exigir um campo novo, o modelo precisa recebê-lo (ou a API, adaptada)."""
    from politica import campos_exigidos
    faltando = campos_exigidos(POL) - set(features)
    assert not faltando, f"a política exige campos que o modelo não recebe: {faltando}"
