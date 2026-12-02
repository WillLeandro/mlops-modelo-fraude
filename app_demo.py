"""Tela de demonstração (Streamlit): pedidos para a API, troca de champion no MLflow e monitoramento.

VÁRIOS MODELOS
    O seletor no topo escolhe o modelo do catálogo (config/modelos.yaml): CDC Energia, Fraude... As três abas
    passam a mostrar só aquele modelo: a API dele, as versões dele no MLflow, o Gate dele e o monitoramento dele.

COMO RODAR (na raiz do projeto, com o MLflow e as APIs já no ar)
    streamlit run app_demo.py
    Abre em http://localhost:8501

O QUE A TELA PEDE (CDC Energia; a fraude tem o formulário dela, e um modelo novo ganha um automático)
    Só quatro dados do cliente: idade, renda, valor e prazo. O resto é montado aqui:
      - score externo: "consultado" num bureau SIMULADO (consultar_bureau), como seria na vida real;
      - dados da conta de energia: valores padrão, editáveis em "Dados da conta de energia";
      - razões (parcela/renda e parcela/fatura): CALCULADAS a partir do valor, do prazo, da renda e da fatura.
    Na vida real, quem monta essas variáveis é o sistema de originação ou a feature store, não o vendedor.
"""
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import altair as alt
import mlflow
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yaml
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")     # o mesmo padrão do api.py

# Como os scripts são chamados. {modelo} é a chave do catálogo do modelo escolhido no topo da tela.
#   python scripts/avaliar_candidata.py <versao> --modelo <chave>     (roda o Gate SEM promover)
CMD_AVALIAR = [sys.executable, "scripts/avaliar_candidata.py", "{versao}", "--modelo", "{modelo}"]
#   python scripts/reverter_champion.py <versao> "<nome>" "<motivo>" --modelo <chave>
#   python scripts/promover.py <versao> "<nome do aprovador>" --modelo <chave>
CMD_ROLLBACK = [sys.executable, "scripts/reverter_champion.py", "{versao}", "{quem}", "{motivo}", "--modelo", "{modelo}"]
CMD_PROMOVER = [sys.executable, "scripts/promover.py", "{versao}", "{aprovador}", "--modelo", "{modelo}"]

# Valores padrão da conta de energia (mesma escala dos testes do MVP).
PADRAO_CONTA = {"valor_medio_fatura": 180.0, "meses_titular_conta": 60, "atrasos_fatura_12m": 0}

# Monitoramento: os MESMOS arquivos que scripts/monitorar.py usa (um log e um alertas.log para todos os modelos;
# referência, Gate e limites por modelo, indicados no catálogo).
CAMINHO_DB = os.getenv("DB_DECISOES", str(RAIZ / "decisoes.db"))
CAMINHO_ALERTAS = RAIZ / "alertas.log"
COLUNAS_RESULTADO = ("p_mau", "decisao", "limite_liberado")
STATUS = {"ok": "🟢 ok", "atencao": "🟡 atenção", "acao": "🔴 ação", "insuficiente": "⚪ poucos dados"}
LEITURA = {"ok": "estável", "atencao": "mudou um pouco: acompanhar", "acao": "mudou muito: investigar"}
COR_REFERENCIA, COR_ATUAL = "#338ced", "#e76624"            # azul e laranja (paleta validada, tema escuro)
COR_STATUS = {"ok": "#0aac23", "atenção": "#fbb315", "ação": "#dc3c3d"}   # cores de status (só para status)

# O cálculo de PSI/CSI vem do MESMO módulo do job de monitoramento: tela e alerta nunca discordam.
sys.path.insert(0, str(RAIZ / "src"))
try:
    from monitoramento import classificar_psi, comparar, psi as calcular_psi
except ImportError:
    comparar = None
from catalogo import MODELO_LEGADO, caminho_referencia as _caminho_referencia, chave_padrao, chaves  # noqa: E402
from catalogo import modelo as info_modelo  # noqa: E402
from politica import rotulos, tem_limite  # noqa: E402

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

st.set_page_config(page_title="Demo MLOps - Plataforma de modelos", layout="wide")
st.title("Demo MLOps — Plataforma de modelos")
if "historico" not in st.session_state:
    st.session_state.historico = []


def _trocou_modelo() -> None:
    """Ao trocar de modelo, fecha janelas e mensagens que eram do modelo anterior."""
    for chave in ("ficha_versao", "confirmar", "resultado_mlflow"):
        st.session_state.pop(chave, None)


# ------------------------- QUAL MODELO (catálogo) -------------------------
# Tudo abaixo (API, MLflow, Gate, monitoramento) passa a falar deste modelo.
CHAVES = chaves()
sel1, sel2 = st.columns([1, 3])
CHAVE = sel1.selectbox("Modelo", CHAVES, index=CHAVES.index(chave_padrao()), key="modelo_escolhido",
                       format_func=lambda c: info_modelo(c)["titulo"], on_change=_trocou_modelo)
INFO = info_modelo(CHAVE)
MODELO, ALIAS, API, TXT = INFO["nome_registro"], INFO["alias"], INFO["api_url"], INFO["textos"]
with open(INFO["politica"], encoding="utf-8") as f:
    POL = yaml.safe_load(f)
APROVADO, COM_LIMITE = rotulos(POL)["aprovado"], tem_limite(POL)    # "aprovado" no CDC, "seguir" na fraude
sel2.markdown(f"**{INFO.get('problema', '')}**")
sel2.caption(f"Dono do negócio: {INFO.get('dono_do_negocio', '—')} · MLflow: `{MODELO}` · API: {API} · decisões: "
             + " / ".join(f"`{r}`" for r in dict.fromkeys(rotulos(POL).values())))


def reais(v) -> str:
    """R$ no padrão brasileiro: R$ 1.460,00."""
    return "R$ " + f"{float(v):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def dec(v, casas: int = 3) -> str:
    """Número decimal com vírgula: 0,253."""
    return f"{float(v):.{casas}f}".replace(".", ",")


def pp(v) -> str:
    """Diferença entre duas porcentagens, em pontos percentuais: +2,3 p.p."""
    return f"{float(v) * 100:+.1f} p.p.".replace(".", ",", 1)


def pct(v, casas: int = 1) -> str:
    return f"{float(v):.{casas}%}".replace(".", ",")


def consultar_bureau() -> int:
    """SIMULA a consulta do score externo num bureau (Serasa, Boa Vista...).
    Na vida real, seria uma chamada à API do bureau com o CPF do cliente. Aqui, sorteia um score realista."""
    return int(np.clip(np.random.default_rng().normal(650, 120), 300, 950))


def montar_pedido(idade, renda_reais, valor, prazo, score, fatura, meses_conta, atrasos) -> dict:
    """Transforma os dados simples do cliente nas 10 variáveis que o modelo espera."""
    parcela = valor / prazo                                   # simplificação da demo: sem juros
    return {
        "idade": float(idade),
        "renda_mil": round(renda_reais / 1000, 3),            # o modelo recebe a renda em R$ mil
        "valor_medio_fatura": float(fatura),
        "meses_titular_conta": float(meses_conta),
        "atrasos_fatura_12m": float(atrasos),
        "score_externo": float(score),
        "valor_solicitado": float(valor),
        "prazo_meses": float(prazo),
        "parcela_sobre_renda": round(parcela / renda_reais, 4),   # fração: 0,06 = 6% da renda
        "parcela_sobre_fatura": round(parcela / fatura, 4),
    }


def montar_pedido_fraude(idade, renda_reais, valor, score, meses_conta, dias_troca, tentativas,
                         dispositivo_novo, divergencia, madrugada) -> dict:
    """Variáveis do modelo de fraude. Na vida real, os sinais (aparelho, horário, tentativas) vêm do app e do
    antifraude do dispositivo, não do vendedor."""
    return {
        "idade": float(idade), "renda_mil": round(renda_reais / 1000, 3),
        "meses_titular_conta": float(meses_conta), "score_externo": float(score),
        "valor_solicitado": float(valor), "valor_sobre_renda": round(valor / renda_reais, 4),
        "dias_desde_troca_telefone": float(dias_troca), "tentativas_24h": float(tentativas),
        "dispositivo_novo": float(dispositivo_novo), "divergencia_endereco": float(divergencia),
        "solicitacao_madrugada": float(madrugada),
    }


def pedir_decisao(dados: dict) -> dict:
    """Envia um pedido para POST /decidir. Se a API recusar, mostra o motivo na tela."""
    r = requests.post(f"{API}/decidir", json={"id_cliente": str(uuid.uuid4()), **dados}, timeout=10)
    if r.status_code != 200:
        st.error(f"A API respondeu {r.status_code}: {r.text[:800]}")
        st.stop()
    return {**dados, **r.json(), "_chave": CHAVE}


@st.cache_data(ttl=30, show_spinner="Lendo o MLflow...")
def ler_registro(modelo: str, alias: str):
    """Versões do modelo com tags e métricas. Fica em cache por 30 s (por modelo) para não consultar o MLflow a
    cada clique."""
    try:
        champ = client.get_model_version_by_alias(modelo, alias).version
    except Exception:
        champ = None
    versoes = []
    for v in client.search_model_versions(f"name='{modelo}'"):
        run = client.get_run(v.run_id) if v.run_id else None
        metricas = run.data.metrics if run else {}
        params, run_tags = (dict(run.data.params), dict(run.data.tags)) if run else ({}, {})
        versoes.append({"versao": str(v.version), "criada_em": pd.to_datetime(v.creation_timestamp, unit="ms", utc=True),
                        "tags": dict(v.tags or {}), "metricas": dict(metricas),
                        # O QUE é esta versão (o treino grava): variante, algoritmo, quantas variáveis.
                        # Versões de antes das variantes (run "treino_logit") são a variante base.
                        "variante": run_tags.get("variante") or params.get("variante") or
                                    ("base" if run_tags.get("mlflow.runName") == "treino_logit" else "—"),
                        "variante_descricao": run_tags.get("variante_descricao", ""),
                        "algoritmo": params.get("algoritmo", "—"), "n_variaveis": params.get("n_variaveis"),
                        "variaveis_fora": params.get("variaveis_fora", "")})
    versoes.sort(key=lambda x: int(x["versao"]), reverse=True)
    return versoes, champ


def quando(valor):
    """Tag de data (ISO, UTC) -> Timestamp no horário de Brasília. Vazio ou inválido -> None."""
    if not valor:
        return None
    t = pd.to_datetime(valor, utc=True, errors="coerce")
    return None if pd.isna(t) else t.tz_convert("America/Sao_Paulo")


def data_br(t) -> str:
    return "—" if t is None or pd.isna(t) else t.strftime("%d/%m/%Y %H:%M")


def tempo_desde(t) -> str:
    if t is None:
        return ""
    d = pd.Timestamp.now(tz="America/Sao_Paulo") - t
    if d.days >= 1:
        return f"há {d.days} dia(s)"
    horas = int(d.total_seconds() // 3600)
    return f"há {horas} h" if horas else f"há {max(int(d.total_seconds() // 60), 0)} min"


def situacao(v: dict, champ) -> str:
    """Em que pé está cada versão, a partir das tags que o promover.py, o retreino e o rollback gravam."""
    t = v["tags"]
    if v["versao"] == champ:
        return "⭐ champion"
    # Avaliação no Gate SEM promover (avaliar_candidata.py): vale se for o evento mais recente da versão.
    aval, prom = quando(t.get("gate_avaliacao_em")), quando(t.get("gate_executado_em"))
    if aval is not None and (prom is None or aval > prom):
        if t.get("gate_avaliacao") == "reprovou":
            return "❌ reprovada no Gate (avaliação)"
        if t.get("gate_avaliacao") == "passou" and not t.get("aprovado_por"):
            return "⏳ candidata (aguardando aprovação)"
    if t.get("gate_testes") == "reprovado":
        return "❌ reprovada no Gate"
    retirada, entrou = quando(t.get("retirada_por_rollback_em")), quando(t.get("gate_executado_em"))
    if retirada is not None and (entrou is None or retirada >= entrou):
        return "↩️ retirada por rollback"
    if t.get("aprovado_por") or t.get("gate_testes") == "aprovado":
        return "✅ aprovada (fora de produção)"
    return "registrada"


def entrada_do_champion(v: dict):
    """Quando e por quem a versão virou champion pela última vez (promoção ou rollback para ela)."""
    t = v["tags"]
    eventos = [(quando(t.get("gate_executado_em")), t.get("aprovado_por"), "promoção"),
               (quando(t.get("rollback_em")), t.get("rollback_por"), "rollback")]
    eventos = [e for e in eventos if e[0] is not None]
    return max(eventos, key=lambda e: e[0]) if eventos else (None, None, None)


def historico_de_mudancas(versoes: list) -> pd.DataFrame:
    """Linha do tempo montada a partir das tags gravadas em cada versão."""
    ev = []
    for v in versoes:
        n, t = v["versao"], v["tags"]
        if quando(t.get("retreino_em")):
            ev.append((quando(t["retreino_em"]), f"v{n}", "Retreino automático",
                       f"Candidata criada (motivo: {t.get('retreino_motivo', '—')})", "sistema"))
        if quando(t.get("gate_avaliacao_em")):
            ev.append((quando(t["gate_avaliacao_em"]), f"v{n}", "Gate automático",
                       f"Resultado: {t.get('gate_avaliacao', '—')}", "sistema"))
        if quando(t.get("gate_executado_em")):
            if t.get("gate_testes") == "reprovado":
                ev.append((quando(t["gate_executado_em"]), f"v{n}", "Promoção recusada",
                           "Reprovada no Gate: o champion continuou o mesmo", t.get("aprovado_por") or "—"))
            else:
                antes = t.get("substituiu_versao")
                detalhe = f"Virou champion (substituiu a v{antes})" if antes and antes.isdigit() else "Virou champion"
                ev.append((quando(t["gate_executado_em"]), f"v{n}", "Promoção", detalhe, t.get("aprovado_por") or "—"))
        if quando(t.get("rollback_em")):
            ev.append((quando(t["rollback_em"]), f"v{n}", "Rollback",
                       f"Voltou a ser champion (saiu a v{t.get('rollback_de', '?')}). "
                       f"Motivo: {t.get('rollback_motivo', '—')}", t.get("rollback_por") or "—"))
    hist = pd.DataFrame(ev, columns=["quando", "versão", "evento", "detalhe", "quem"])
    return hist.sort_values("quando", ascending=False) if not hist.empty else hist


def recarregar_api() -> tuple:
    """Pede para a API passar a usar o champion atual do MLflow. Devolve (tipo, mensagem)."""
    try:
        rec = requests.post(f"{API}/recarregar", timeout=60)
    except Exception:
        return "warning", "O MLflow foi atualizado, mas a API está fora do ar. Suba a API de novo."
    if rec.status_code == 200:
        return "success", f"A API agora responde com a v{rec.json()['versao_modelo']}."
    return "warning", (f"O MLflow foi atualizado, mas a API não recarregou ({rec.status_code}): "
                       f"{rec.text[:300]}. Reinicie a API.")


def executar_acao(titulo: str, cmd: list, msg_falha: str) -> None:
    """Roda o script (promover ou rollback), recarrega a API se deu certo e guarda o resultado para mostrar."""
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=RAIZ)
    mensagens = []
    if r.returncode == 0:
        mensagens.append(("success", f"{titulo}: concluído."))
        mensagens.append(recarregar_api())
    else:
        mensagens.append(("warning", msg_falha))
    ler_registro.clear()
    st.session_state.resultado_mlflow = {"saida": (r.stdout + r.stderr)[-4000:] or "(sem saída)",
                                         "mensagens": mensagens}


@st.cache_data(ttl=300, show_spinner="Lendo a ficha no MLflow...")
def detalhes_versao(modelo: str, versao: str) -> dict:
    """Tudo sobre uma versão: registro, run de treino (parâmetros, métricas, quem treinou), features e artefatos."""
    mv = client.get_model_version(modelo, versao)
    d = {"versao": versao, "descricao": mv.description or "", "run_id": mv.run_id, "fonte": mv.source,
         "criada_em": pd.to_datetime(mv.creation_timestamp, unit="ms", utc=True), "tags": dict(mv.tags or {}),
         "params": {}, "metricas": {}, "run_tags": {}, "run_nome": None, "experimento": None,
         "inicio": None, "fim": None, "entradas": [], "saidas": [], "flavors": {}, "artefatos": []}
    if mv.run_id:
        run = client.get_run(mv.run_id)
        d.update(params=dict(run.data.params), metricas=dict(run.data.metrics),
                 run_tags={k: v for k, v in run.data.tags.items()}, experimento=run.info.experiment_id,
                 run_nome=run.data.tags.get("mlflow.runName"),
                 inicio=pd.to_datetime(run.info.start_time, unit="ms", utc=True) if run.info.start_time else None,
                 fim=pd.to_datetime(run.info.end_time, unit="ms", utc=True) if run.info.end_time else None)
        try:
            d["artefatos"] = [(a.path, a.is_dir) for a in client.list_artifacts(mv.run_id)]
        except Exception:
            pass
    try:
        info = mlflow.models.get_model_info(f"models:/{modelo}/{versao}")
        if info.signature is not None:
            d["entradas"] = info.signature.inputs.to_dict()
            d["saidas"] = info.signature.outputs.to_dict() if info.signature.outputs else []
        d["flavors"] = {k: {kk: str(vv) for kk, vv in v.items() if "version" in kk or kk in ("loader_module",)}
                        for k, v in (info.flavors or {}).items()}
    except Exception:
        pass
    return d


def _abrir_ficha() -> None:
    """Callback do clique na tabela de versões: guarda qual versão abrir."""
    sel = st.session_state.get("tabela_versoes")
    linhas = sel.selection.rows if sel is not None else []
    ordem = st.session_state.get("_ordem_tabela_versoes", [])
    if linhas and linhas[0] < len(ordem):
        st.session_state.ficha_versao = ordem[linhas[0]]


def _fechar_ficha() -> None:
    st.session_state.pop("ficha_versao", None)


def _janela_grande(titulo: str):
    try:
        return st.dialog(titulo, width="large", on_dismiss=_fechar_ficha)
    except TypeError:
        return st.dialog(titulo, width="large")


@_janela_grande("Ficha da versão")
def ficha_versao(versao: str, champ, sit: str) -> None:
    try:
        d = detalhes_versao(MODELO, versao)
    except Exception as e:
        st.error(f"Não consegui ler a v{versao} no MLflow: {e}")
        if st.button("Fechar"):
            _fechar_ficha()
            st.rerun()
        return
    t, m = d["tags"], d["metricas"]

    st.markdown(f"### {MODELO} · v{versao}")
    st.caption(sit)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC (fora do tempo)", dec(m["auc_oot"]) if "auc_oot" in m else "—")
    c2.metric("KS (fora do tempo)", dec(m["ks_oot"]) if "ks_oot" in m else "—")
    c3.metric("Treinada por", d["run_tags"].get("mlflow.user", "—"))
    c4.metric("Aprovada por", t.get("aprovado_por") or "—")

    abas = st.tabs(["Resumo", "Features", "Parâmetros", "Métricas", "Gate e auditoria", "Artefatos"])
    with abas[0]:
        resumo = {
            "Versão": f"v{versao}",
            "Situação": sit,
            "Registrada em": data_br(d["criada_em"].tz_convert("America/Sao_Paulo")),
            "Origem": t.get("origem", "treino manual"),
            "Treino (run)": f"{d['run_nome'] or '—'} · id {d['run_id'] or '—'}",
            "Duração do treino": (f"{(d['fim'] - d['inicio']).total_seconds():.0f} s"
                                  if d["inicio"] is not None and d["fim"] is not None else "—"),
            "Tipo de modelo": ", ".join(k for k in d["flavors"] if k != "python_function") or "—",
            "Código de origem": d["run_tags"].get("mlflow.source.name", "—"),
            "Commit do código": d["run_tags"].get("mlflow.source.git.commit", "—"),
        }
        st.dataframe(pd.DataFrame(resumo.items(), columns=["campo", "valor"]), hide_index=True, width="stretch")
        if d["descricao"]:
            st.markdown("**Descrição registrada no MLflow**")
            st.text(d["descricao"])
    with abas[1]:
        if d["entradas"]:
            ent = pd.DataFrame(d["entradas"]).rename(columns={"name": "feature", "type": "tipo",
                                                              "required": "obrigatória"})
            ent = ent[[c for c in ("feature", "tipo", "obrigatória") if c in ent] +
                      [c for c in ent.columns if c not in ("feature", "tipo", "obrigatória")]]
            st.dataframe(ent, hide_index=True, width="stretch")
            st.caption(f"{len(ent)} variáveis de entrada, lidas da assinatura (signature) do modelo. "
                       "São exatamente os campos que a API exige.")
            if d["saidas"]:
                st.caption("Saída: " + ", ".join(f"{x.get('name', 'previsão')} ({x.get('type')})" for x in d["saidas"]))
        else:
            st.info("Esta versão foi registrada sem assinatura (signature): não dá para listar as features.")
    with abas[2]:
        if d["params"]:
            st.dataframe(pd.DataFrame(sorted(d["params"].items()), columns=["parâmetro", "valor"]),
                         hide_index=True, width="stretch")
        else:
            st.caption("Nenhum parâmetro registrado no treino.")
    with abas[3]:
        if m:
            st.dataframe(pd.DataFrame([(k, dec(v, 4)) for k, v in sorted(m.items())], columns=["métrica", "valor"]),
                         hide_index=True, width="stretch")
            st.caption("Sufixo _oot = fora do tempo (dados posteriores ao treino); _treino = na base de treino.")
        else:
            st.caption("Nenhuma métrica registrada.")
    with abas[4]:
        nomes = {"gate_testes": "Resultado do Gate", "gate_versao": "Versão do Gate", "gate_executado_em": "Gate executado em",
                 "gate_falhou_em": "Testes que falharam", "aprovado_por": "Aprovado por",
                 "substituiu_versao": "Substituiu a versão", "gate_avaliacao": "Gate automático (retreino)",
                 "gate_avaliacao_em": "Gate automático em", "retreino_motivo": "Motivo do retreino",
                 "retreino_em": "Retreino em", "champion_na_epoca": "Champion na época do retreino",
                 "rollback_por": "Rollback por", "rollback_em": "Rollback em", "rollback_de": "Rollback saindo da versão",
                 "rollback_motivo": "Motivo do rollback", "retirada_por_rollback_em": "Retirada por rollback em"}
        datas = {"gate_executado_em", "gate_avaliacao_em", "retreino_em", "rollback_em", "retirada_por_rollback_em"}
        linhas_aud = [(nomes[k], data_br(quando(t[k])) if k in datas else t[k]) for k in nomes if t.get(k)]
        outras = [(k, v) for k, v in t.items() if k not in nomes]
        if linhas_aud:
            st.dataframe(pd.DataFrame(linhas_aud, columns=["campo", "valor"]), hide_index=True, width="stretch")
        else:
            st.caption("Esta versão ainda não passou pelo Gate nem por rollback.")
        if outras:
            with st.expander("Outras tags"):
                st.dataframe(pd.DataFrame(outras, columns=["tag", "valor"]), hide_index=True, width="stretch")
    with abas[5]:
        if d["artefatos"]:
            st.dataframe(pd.DataFrame([(("📁 " if dir_ else "📄 ") + caminho) for caminho, dir_ in d["artefatos"]],
                                      columns=["arquivo"]), hide_index=True, width="stretch")
            st.caption("Arquivos salvos no run de treino (modelo, relatórios do Gate, gráficos...).")
        else:
            st.caption("Nenhum artefato encontrado no run.")

    st.divider()
    l1, l2, l3 = st.columns([2, 2, 1])
    l1.link_button("Abrir esta versão no MLflow", f"{MLFLOW_URI}/#/models/{MODELO}/versions/{versao}",
                   width="stretch")
    if d["run_id"] and d["experimento"]:
        l2.link_button("Abrir o treino (run) no MLflow",
                       f"{MLFLOW_URI}/#/experiments/{d['experimento']}/runs/{d['run_id']}", width="stretch")
    if l3.button("Fechar", width="stretch"):
        _fechar_ficha()
        st.rerun()


def _limpar_confirmacao() -> None:
    st.session_state.pop("confirmar", None)


def _janela(titulo: str):
    """Janela de confirmação. Fechar no X também cancela (on_dismiss, nas versões que têm)."""
    try:
        return st.dialog(titulo, on_dismiss=_limpar_confirmacao)
    except TypeError:                                        # Streamlit mais antigo, sem on_dismiss
        return st.dialog(titulo)


@_janela("Confirmar promoção")
def confirmar_promocao(alvo: str, aprovador: str, champ) -> None:
    st.write(f"**{INFO['titulo']}** (`{MODELO}`)")
    st.write(f"A **v{alvo}** vai passar pelo **Gate** e, se for aprovada, **substitui a v{champ}** em produção.")
    st.write(f"Aprovação registrada em nome de: **{aprovador}**")
    c1, c2 = st.columns(2)
    if c1.button("Confirmar e promover", type="primary", width="stretch"):
        _limpar_confirmacao()
        executar_acao(f"Promoção da v{alvo}",
                      [p.format(versao=alvo, aprovador=aprovador, modelo=CHAVE) for p in CMD_PROMOVER],
                      "Gate reprovou (ou o promover.py deu erro): o champion continua valendo.")
        st.rerun()
    if c2.button("Cancelar", width="stretch"):
        _limpar_confirmacao()
        st.rerun()


@_janela("Confirmar rollback")
def confirmar_rollback(destino: str, quem: str, motivo: str, champ) -> None:
    st.write(f"**{INFO['titulo']}** (`{MODELO}`)")
    st.write(f"O champion vai **voltar da v{champ} para a v{destino}**. O Gate não roda de novo, porque a "
             f"v{destino} já foi aprovada antes.")
    st.write(f"**Quem autoriza:** {quem}  \n**Motivo:** {motivo}")
    c1, c2 = st.columns(2)
    if c1.button("Confirmar rollback", type="primary", width="stretch"):
        _limpar_confirmacao()
        executar_acao(f"Rollback para a v{destino}",
                      [p.format(versao=destino, quem=quem, motivo=motivo, modelo=CHAVE) for p in CMD_ROLLBACK],
                      "O rollback foi recusado: o champion continua o mesmo.")
        st.rerun()
    if c2.button("Cancelar", width="stretch"):
        _limpar_confirmacao()
        st.rerun()


# ------------------------- FUNÇÕES DO MONITORAMENTO -------------------------
def ler_decisoes() -> pd.DataFrame:
    """Lê o log de decisões que as APIs gravam (o mesmo que o monitorar.py lê), só do modelo escolhido.
    Linhas de antes do catálogo (sem a coluna modelo) contam como CDC, o único modelo que existia."""
    if not Path(CAMINHO_DB).exists():
        return pd.DataFrame()
    with sqlite3.connect(CAMINHO_DB) as con:
        log = pd.read_sql("select * from decisoes", con)
    log["modelo"] = log["modelo"].fillna(MODELO_LEGADO) if "modelo" in log else MODELO_LEGADO
    log["versao_modelo"] = log["versao_modelo"].astype(str)
    return log[log["modelo"] == MODELO].reset_index(drop=True)


def caminho_referencia(versao: str) -> Path:
    return _caminho_referencia(CHAVE, versao)          # referencia/<modelo>/referencia_v<N>.csv


@st.cache_data(show_spinner=False)
def _ler_csv(caminho: str, modificado_em: float) -> pd.DataFrame:
    return pd.read_csv(caminho)                     # `modificado_em` invalida o cache quando o arquivo muda


def ler_referencia(versao: str):
    caminho = caminho_referencia(versao)
    return _ler_csv(str(caminho), caminho.stat().st_mtime) if caminho.exists() else None


def features_da_referencia(ref: pd.DataFrame) -> list:
    return [c for c in ref.columns if c not in COLUNAS_RESULTADO]       # mesma regra do monitorar.py


def pedidos_da_referencia(ref: pd.DataFrame, n: int, crise: bool = False) -> list:
    """Sorteia clientes PARECIDOS com os do treino (linhas da referência).
    Com crise=True, piora o público, mexendo só nas variáveis que o modelo tem:
      - CDC: renda 30% menor, mais atrasos e score mais baixo;
      - fraude ("ataque"): mais aparelhos novos, pedidos de madrugada, rajadas de tentativas e telefone trocado há pouco."""
    rng = np.random.default_rng()
    amostra = ref[features_da_referencia(ref)].sample(n, replace=True).reset_index(drop=True).astype(float)
    if crise and "dispositivo_novo" in amostra:
        amostra["dispositivo_novo"] = np.where(rng.random(n) < 0.4, 1.0, amostra["dispositivo_novo"])
        if "solicitacao_madrugada" in amostra:
            amostra["solicitacao_madrugada"] = np.where(rng.random(n) < 0.25, 1.0, amostra["solicitacao_madrugada"])
        if "tentativas_24h" in amostra:
            amostra["tentativas_24h"] += rng.poisson(0.6, n)
        if "dias_desde_troca_telefone" in amostra:
            amostra["dias_desde_troca_telefone"] = (amostra["dias_desde_troca_telefone"] * 0.4).round()
        return amostra.to_dict("records")
    if crise:
        if "renda_mil" in amostra:
            amostra["renda_mil"] = (amostra["renda_mil"] * 0.7).round(3)
            if "parcela_sobre_renda" in amostra:                         # mesma parcela, renda menor
                amostra["parcela_sobre_renda"] = (amostra["parcela_sobre_renda"] / 0.7).round(4)
        if "atrasos_fatura_12m" in amostra:
            amostra["atrasos_fatura_12m"] += rng.poisson(1.0, n)
        if "score_externo" in amostra:
            amostra["score_externo"] = (amostra["score_externo"] - 80).clip(0, 1000)
    return amostra.to_dict("records")


def enviar_lote(pedidos: list) -> list:
    barra = st.progress(0.0, text=f"Enviando {len(pedidos)} pedidos para a API...")
    respostas = []
    for i, p in enumerate(pedidos, 1):
        respostas.append(pedir_decisao(p))
        barra.progress(i / len(pedidos), text=f"Enviando pedidos para a API... {i}/{len(pedidos)}")
    barra.empty()
    return respostas


def distribuicao_por_faixa(ref_score, atual_score, faixas: int) -> pd.DataFrame:
    """% de clientes por faixa de risco, com as faixas cortadas nos decis da REFERÊNCIA (como no PSI)."""
    ref_score, atual_score = np.asarray(ref_score, float), np.asarray(atual_score, float)
    cortes = np.unique(np.quantile(ref_score, np.linspace(0, 1, faixas + 1)[1:-1]))
    bordas = np.concatenate([[-np.inf], cortes, [np.inf]])
    rotulos = [f"{i:02d}" for i in range(1, len(bordas))]
    return pd.DataFrame({"Referência (treino)": np.histogram(ref_score, bordas)[0] / len(ref_score),
                             "Atual (produção)": np.histogram(atual_score, bordas)[0] / len(atual_score)},
                        index=pd.Index(rotulos, name="faixa de risco (1 = menor risco)"))


def grafico_distribuicao(dist: pd.DataFrame) -> alt.LayerChart:
    """Barras agrupadas (treino x produção) por faixa de risco, com rótulos em % e eixo começando no zero."""
    series = list(dist.columns)
    longo = dist.reset_index(names="faixa").melt(id_vars="faixa", var_name="serie", value_name="pct")
    longo["rotulo"] = longo["pct"].map(lambda v: f"{v:.1%}".replace(".", ","))
    tema = getattr(getattr(st.context, "theme", None), "type", None)
    cor_texto = "#191919" if tema == "light" else "#efefef"

    base = alt.Chart(longo).encode(
        x=alt.X("faixa:N", title="Faixa de risco (1 = menor risco, 10 = maior risco)",
                axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.35)),   # espaço ENTRE as faixas
        xOffset=alt.XOffset("serie:N", sort=series, scale=alt.Scale(paddingInner=0.04)),  # treino e produção juntos
        y=alt.Y("pct:Q", title="% dos clientes",
                scale=alt.Scale(domain=[0, float(longo["pct"].max()) * 1.2], nice=True),   # folga p/ o rótulo
                axis=alt.Axis(format=".0%", tickCount=5)),
    )
    barras = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("serie:N", sort=series, title=None,
                        scale=alt.Scale(domain=series, range=[COR_REFERENCIA, COR_ATUAL]),
                        legend=alt.Legend(orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("faixa:N", title="Faixa"), alt.Tooltip("serie:N", title="Base"),
                 alt.Tooltip("rotulo:N", title="% dos clientes")],
    )
    # Rótulos a 45°, CENTRALIZADOS sobre a própria barra. No Vega, dx/dy valem depois da rotação, então
    # subir 16 px na tela vira dx=+11 e dy=-11 no eixo inclinado. Assim o texto não invade a barra vizinha.
    rotulos = base.mark_text(angle=315, align="center", baseline="middle", dx=10, dy=-10, fontSize=10,
                             color=cor_texto).encode(text="rotulo:N")
    return (barras + rotulos).properties(height=360)


def _cor_texto() -> str:
    tema = getattr(getattr(st.context, "theme", None), "type", None)
    return "#191919" if tema == "light" else "#efefef"


def serie_no_tempo(log_v: pd.DataFrame, ref: pd.DataFrame, cfg: dict, granularidade: str) -> tuple:
    """PSI do score e taxa de aprovação por período (dia ou hora), com o MESMO cálculo do job.
    Períodos com menos decisões que o mínimo do YAML ficam de fora (o PSI oscilaria por acaso)."""
    passo = {"Dia": "D", "Hora": "h", "10 min": "10min"}[granularidade]
    df = log_v.assign(periodo=log_v["quando"].dt.floor(passo).dt.tz_localize(None))
    linhas, pulados = [], 0
    for periodo, g in df.groupby("periodo"):
        if len(g) < cfg["minimo_decisoes"]:
            pulados += 1
            continue
        v = calcular_psi(ref["p_mau"], g["p_mau"], cfg["psi"]["faixas"])
        linhas.append({"periodo": periodo, "decisoes": len(g), "psi": v, "status": classificar_psi(v, cfg),
                       "aprovacao": float((g["decisao"] == APROVADO).mean())})
    return pd.DataFrame(linhas), pulados


def _eixo_tempo(granularidade: str) -> alt.X:
    fmt = {"Dia": "%d/%m", "Hora": "%d/%m %Hh", "10 min": "%H:%M"}[granularidade]
    return alt.X("periodo:T", title=None, axis=alt.Axis(format=fmt, labelAngle=0, tickCount=8))


def grafico_psi_no_tempo(serie: pd.DataFrame, a: float, b: float, granularidade: str) -> alt.LayerChart:
    """Linha do PSI por período sobre as faixas ok / atenção / ação do YAML."""
    topo = max(float(serie["psi"].max()) * 1.2, b * 1.6)
    faixas = pd.DataFrame([{"ini": 0, "fim": a, "faixa": "ok"}, {"ini": a, "fim": b, "faixa": "atenção"},
                           {"ini": b, "fim": topo, "faixa": "ação"}])
    escala_y = alt.Scale(domain=[0, topo], nice=False)
    fundo = alt.Chart(faixas).mark_rect(opacity=0.14).encode(
        y=alt.Y("ini:Q", scale=escala_y, title="PSI do score",
                axis=alt.Axis(tickCount=6, labelExpr="replace(datum.label, '.', ',')")), y2="fim:Q",
        color=alt.Color("faixa:N", title=None, scale=alt.Scale(domain=list(COR_STATUS), range=list(COR_STATUS.values())),
                        legend=alt.Legend(orient="top", direction="horizontal", symbolOpacity=0.6)))
    s = serie.assign(psi_txt=serie["psi"].map(lambda v: f"{v:.3f}".replace(".", ",")),
                     status_txt=serie["status"].map(lambda x: STATUS[x]),
                     aprov_txt=serie["aprovacao"].map(lambda v: f"{v:.1%}".replace(".", ",")))
    dica = [alt.Tooltip("periodo:T", title="Período", format="%d/%m/%Y %H:%M"),
            alt.Tooltip("psi_txt:N", title="PSI"), alt.Tooltip("status_txt:N", title="Status"),
            alt.Tooltip("decisoes:Q", title="Decisões")]
    base = alt.Chart(s).encode(x=_eixo_tempo(granularidade), y=alt.Y("psi:Q", scale=escala_y))
    linha = base.mark_line(color=COR_ATUAL, strokeWidth=2)
    pontos = base.mark_point(filled=True, size=80, color=COR_ATUAL, stroke="#191919", strokeWidth=2).encode(tooltip=dica)
    ultimo = base.transform_window(ordem="rank()", sort=[alt.SortField("periodo", order="descending")]) \
        .transform_filter(alt.datum.ordem == 1) \
        .mark_text(dy=-14, fontSize=12, fontWeight="bold", color=_cor_texto()).encode(text="psi_txt:N")
    return (fundo + linha + pontos + ultimo).properties(height=280)


def grafico_aprovacao_no_tempo(serie: pd.DataFrame, aprov_ref: float, var_ok: float,
                               granularidade: str, titulo: str = "Taxa de aprovação") -> alt.LayerChart:
    """Taxa de aprovação por período x a do treino, com a faixa 'ok' (variação relativa do YAML) sombreada."""
    lim_inf, lim_sup = aprov_ref * (1 - var_ok), aprov_ref * (1 + var_ok)
    topo = min(1.0, max(float(serie["aprovacao"].max()), lim_sup) * 1.15)
    escala_y = alt.Scale(domain=[0, topo], nice=False)
    s = serie.assign(aprov_txt=serie["aprovacao"].map(lambda v: f"{v:.1%}".replace(".", ",")))
    faixa_ok = alt.Chart(pd.DataFrame([{"ini": lim_inf, "fim": lim_sup}])).mark_rect(
        opacity=0.14, color=COR_STATUS["ok"]).encode(y=alt.Y("ini:Q", scale=escala_y), y2="fim:Q")
    ref_txt = f"treino: {aprov_ref:.1%}".replace(".", ",")
    linha_ref = alt.Chart(pd.DataFrame([{"y": aprov_ref, "t": ref_txt}]))
    regra = linha_ref.mark_rule(color=COR_REFERENCIA, strokeDash=[6, 4], strokeWidth=2).encode(y=alt.Y("y:Q", scale=escala_y))
    regra_txt = linha_ref.mark_text(align="left", dx=4, dy=-8, fontSize=11, color=COR_REFERENCIA).encode(
        y=alt.Y("y:Q", scale=escala_y), x=alt.value(0), text="t:N")
    dica = [alt.Tooltip("periodo:T", title="Período", format="%d/%m/%Y %H:%M"),
            alt.Tooltip("aprov_txt:N", title=titulo), alt.Tooltip("decisoes:Q", title="Decisões")]
    base = alt.Chart(s).encode(x=_eixo_tempo(granularidade),
                               y=alt.Y("aprovacao:Q", scale=escala_y, title=titulo,
                                       axis=alt.Axis(format=".0%")))
    linha = base.mark_line(color=COR_ATUAL, strokeWidth=2)
    pontos = base.mark_point(filled=True, size=80, color=COR_ATUAL, stroke="#191919", strokeWidth=2).encode(tooltip=dica)
    ultimo = base.transform_window(ordem="rank()", sort=[alt.SortField("periodo", order="descending")]) \
        .transform_filter(alt.datum.ordem == 1) \
        .mark_text(dy=-14, fontSize=12, fontWeight="bold", color=_cor_texto()).encode(text="aprov_txt:N")
    return (faixa_ok + regra + regra_txt + linha + pontos + ultimo).properties(height=260)


def grafico_csi(csi: pd.DataFrame, a: float, b: float) -> alt.LayerChart:
    """Uma barra por variável (maior CSI no topo), com as linhas de atenção e ação do YAML."""
    topo = max(float(csi["CSI"].max()), b) * 1.18
    escala_x = alt.Scale(domain=[0, topo], nice=False)
    d = csi.assign(csi_txt=csi["CSI"].map(lambda v: f"{v:.3f}".replace(".", ",")))
    ordem = list(d.sort_values("CSI", ascending=False)["variável"])
    base = alt.Chart(d).encode(y=alt.Y("variável:N", sort=ordem, title=None),
                               x=alt.X("CSI:Q", scale=escala_x, title="CSI (quanto a variável mudou)",
                                       axis=alt.Axis(tickCount=6, labelExpr="replace(datum.label, '.', ',')")))
    barras = base.mark_bar(color=COR_REFERENCIA, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(
        tooltip=[alt.Tooltip("variável:N"), alt.Tooltip("csi_txt:N", title="CSI"), alt.Tooltip("status:N"),
                 alt.Tooltip("leitura:N")])
    valores = base.mark_text(align="left", dx=5, fontSize=11, color=_cor_texto()).encode(text="csi_txt:N")
    limites = pd.DataFrame([{"x": a, "t": f"atenção {a:.2f}".replace(".", ","), "faixa": "atenção"},
                            {"x": b, "t": f"ação {b:.2f}".replace(".", ","), "faixa": "ação"}])
    cores = alt.Scale(domain=["atenção", "ação"], range=[COR_STATUS["atenção"], COR_STATUS["ação"]])
    regras = alt.Chart(limites).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(
        x=alt.X("x:Q", scale=escala_x), color=alt.Color("faixa:N", scale=cores, legend=None))
    regras_txt = alt.Chart(limites).mark_text(align="left", dx=4, y=-8, fontSize=11).encode(
        x=alt.X("x:Q", scale=escala_x), text="t:N", color=alt.Color("faixa:N", scale=cores, legend=None))
    return (barras + valores + regras + regras_txt).properties(height=max(26 * len(d), 120))


def ler_gate() -> dict:
    """Mínimos do Gate DO MODELO ESCOLHIDO, lidos do mesmo YAML que o promover.py usa (indicado no catálogo)."""
    try:
        with open(INFO["gate"], encoding="utf-8") as f:
            g = yaml.safe_load(f) or {}
    except OSError:
        return {}
    des, prom = g.get("desempenho", {}), g.get("promocao", {})
    tol = des.get("tolerancia_auc_vs_champion", prom.get("tolerancia_auc_vs_champion"))   # o gate lê de desempenho
    return {"auc_min": des.get("auc_minimo"), "ks_min": des.get("ks_minimo"),
            "sobreajuste_max": des.get("diferenca_max_auc_treino_oot"),
            "dif_max": des.get("diferenca_max_taxa_mau"), "tol_auc": tol,
            "versao": g.get("gate", {}).get("versao")}


def _regra_com_texto(valor: float, texto: str, cor: str, escala_y, acima: bool = True) -> alt.LayerChart:
    """Linha tracejada de referência, com o texto na ponta direita (acima ou abaixo da linha)."""
    d = pd.DataFrame([{"y": valor, "t": texto}])
    regra = alt.Chart(d).mark_rule(color=cor, strokeDash=[6, 4], strokeWidth=2).encode(y=alt.Y("y:Q", scale=escala_y))
    txt = alt.Chart(d).mark_text(align="right", dx=-4, dy=-8 if acima else 12, fontSize=11, color=cor).encode(
        y=alt.Y("y:Q", scale=escala_y), x=alt.value("width"), text="t:N")
    return regra + txt


def grafico_metrica_versoes(d: pd.DataFrame, titulo: str, minimo=None, piso=None, legenda: bool = False):
    """Um ponto por versão (champion em laranja), com o mínimo do Gate e o piso vs. champion.

    Pontos, e não barras: a diferença entre versões (ex.: 0,70 x 0,73) é pequena perto do zero, e barras
    precisam começar no zero. Com pontos, o eixo pode focar na faixa onde as versões estão."""
    refs = [x for x in (minimo, piso) if x is not None]
    baixo, alto = min([float(d["valor"].min())] + refs), max([float(d["valor"].max())] + refs)
    folga = max((alto - baixo) * 0.35, 0.01)
    escala_y = alt.Scale(domain=[baixo - folga, alto + folga], nice=False, zero=False)
    ordem = sorted(d["versao_lbl"], key=lambda x: int(x[1:]))
    d = d.assign(txt=d["valor"].map(lambda v: f"{v:.3f}".replace(".", ",")))
    papeis = ["champion", "outras versões"]
    base = alt.Chart(d).encode(
        x=alt.X("versao_lbl:N", sort=ordem, title=None, axis=alt.Axis(labelAngle=0, grid=False),
                scale=alt.Scale(padding=0.6)),
        y=alt.Y("valor:Q", scale=escala_y, title=None,
                axis=alt.Axis(tickCount=5, labelExpr="replace(datum.label, '.', ',')")))
    pontos = base.mark_point(filled=True, size=140, stroke="#191919", strokeWidth=2, opacity=1).encode(
        color=alt.Color("papel:N", title=None, scale=alt.Scale(domain=papeis, range=[COR_ATUAL, COR_REFERENCIA]),
                        legend=alt.Legend(orient="top") if legenda else None),
        tooltip=[alt.Tooltip("versao_lbl:N", title="Versão"), alt.Tooltip("txt:N", title=titulo),
                 alt.Tooltip("papel:N", title="Papel")])
    rotulos = base.mark_text(dy=-14, fontSize=11, color=_cor_texto()).encode(text="txt:N")
    camadas = pontos + rotulos
    if piso is not None:
        camadas += _regra_com_texto(piso, "piso vs. champion " + dec(piso), COR_STATUS["atenção"],
                                    escala_y, acima=True)
    if minimo is not None:
        camadas += _regra_com_texto(minimo, "mínimo do Gate " + dec(minimo, 2), COR_STATUS["ação"],
                                    escala_y, acima=False)
    return camadas.properties(height=260, title=alt.TitleParams(titulo, anchor="start", fontSize=13))


def grafico_calibracao(d: pd.DataFrame) -> alt.LayerChart:
    """Taxa de mau prevista x observada (fora do tempo), por versão."""
    series = ["prevista pelo modelo", "observada (real)"]
    ordem = sorted(d["versao_lbl"].unique(), key=lambda x: int(x[1:]))
    d = d.assign(txt=d["valor"].map(lambda v: f"{v:.1%}".replace(".", ",")))
    topo = float(d["valor"].max()) * 1.25
    base = alt.Chart(d).encode(
        x=alt.X("versao_lbl:N", sort=ordem, title=None, axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.35)),
        xOffset=alt.XOffset("tipo:N", sort=series, scale=alt.Scale(paddingInner=0.04)),
        y=alt.Y("valor:Q", title=f"Taxa de {TXT['evento']}", scale=alt.Scale(domain=[0, topo], nice=False),
                # Taxas pequenas (fraude ~2%) com ".0%" repetiam rótulos (2%, 2%, 1%...): uma casa decimal resolve.
                axis=alt.Axis(format=".1%", tickCount=5, labelExpr="replace(datum.label, '.', ',')")))
    barras = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("tipo:N", sort=series, title=None, scale=alt.Scale(domain=series, range=[COR_REFERENCIA, COR_ATUAL]),
                        legend=alt.Legend(orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("versao_lbl:N", title="Versão"), alt.Tooltip("tipo:N", title="Taxa"),
                 alt.Tooltip("txt:N", title="Valor")])
    rotulos = base.mark_text(dy=-7, fontSize=11, color=_cor_texto()).encode(text="txt:N")
    return (barras + rotulos).properties(height=280)


def grafico_treino_x_oot(d: pd.DataFrame) -> alt.LayerChart:
    """Haltere por versão: AUC no treino (azul) e fora do tempo (laranja), ligados por uma linha.
    A distância entre os dois pontos é o sobreajuste. Eixo focado na faixa dos valores (pontos, não barras)."""
    series = ["no treino", "fora do tempo"]
    ordem = sorted(d["versao_lbl"].unique(), key=lambda x: int(x[1:]))
    baixo, alto = float(d["valor"].min()), float(d["valor"].max())
    folga = max((alto - baixo) * 0.15, 0.01)
    escala_y = alt.Scale(domain=[baixo - folga, alto + folga], nice=False, zero=False)
    d = d.assign(txt=d["valor"].map(lambda v: f"{v:.3f}".replace(".", ",")))
    x = alt.X("versao_lbl:N", sort=ordem, title=None, axis=alt.Axis(labelAngle=0, grid=False), scale=alt.Scale(padding=0.6))
    y = alt.Y("valor:Q", scale=escala_y, title="AUC", axis=alt.Axis(tickCount=5, labelExpr="replace(datum.label, '.', ',')"))
    larga = d.pivot(index="versao_lbl", columns="tipo", values="valor").reset_index()
    haste = alt.Chart(larga).mark_rule(strokeWidth=2, color="#8a8a8a").encode(
        x=x, y=alt.Y("no treino:Q", scale=escala_y), y2="fora do tempo:Q")
    base = alt.Chart(d).encode(x=x, y=y)
    pontos = base.mark_point(filled=True, size=140, stroke="#191919", strokeWidth=2, opacity=1).encode(
        color=alt.Color("tipo:N", sort=series, title=None, scale=alt.Scale(domain=series, range=[COR_REFERENCIA, COR_ATUAL]),
                        legend=alt.Legend(orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("versao_lbl:N", title="Versão"), alt.Tooltip("tipo:N", title="AUC"),
                 alt.Tooltip("txt:N", title="Valor")])
    # Treino à direita do ponto, fora do tempo à esquerda: valores próximos não se sobrepõem.
    rot_treino = base.transform_filter(alt.datum.tipo == "no treino").mark_text(
        dx=12, align="left", fontSize=11, color=_cor_texto()).encode(text="txt:N")
    rot_oot = base.transform_filter(alt.datum.tipo == "fora do tempo").mark_text(
        dx=-12, align="right", fontSize=11, color=_cor_texto()).encode(text="txt:N")
    return (haste + pontos + rot_treino + rot_oot).properties(height=300)


def resultado_gate(t: dict) -> str:
    """Último resultado do Gate da versão: promoção (promover.py) ou avaliação sem promover (avaliar_candidata.py)."""
    aval, prom = quando(t.get("gate_avaliacao_em")), quando(t.get("gate_executado_em"))
    if aval is not None and (prom is None or aval > prom):
        return "✅ passou (avaliação)" if t.get("gate_avaliacao") == "passou" else "❌ reprovou (avaliação)"
    if t.get("gate_testes") == "aprovado":
        return "✅ aprovado e promovido"
    if t.get("gate_testes") == "reprovado":
        return "❌ reprovou (promoção)"
    return "não avaliada"


def tabela_lado_a_lado(versoes_sel: list, champ, gate: dict) -> pd.DataFrame:
    """Uma linha por versão: o que mudou (variante), desempenho, sobreajuste, calibração e o resultado do Gate."""
    linhas = []
    for v in sorted(versoes_sel, key=lambda x: int(x["versao"])):
        m, t = v["metricas"], v["tags"]
        res = resultado_gate(t)
        algoritmo = {"LogisticRegression": "regressão logística", "GradientBoostingClassifier": "gradient boosting"}
        # Ordem das colunas = ordem de leitura: o que é, o que o Gate disse, e os números que explicam.
        linhas.append({
            "versão": f"v{v['versao']}" + (" ⭐" if v["versao"] == champ else ""),
            "variante": v["variante"],
            "Gate": "⭐ champion" if v["versao"] == champ else res,
            "falhou em": (t.get("gate_falhou_em") or "—").replace("test_", "")
            if "❌" in res and v["versao"] != champ else "—",
            "AUC fora do tempo": m.get("auc_oot"),
            "treino − fora": (m["auc_treino"] - m["auc_oot"]) if {"auc_treino", "auc_oot"} <= set(m) else None,
            "KS": m.get("ks_oot"),
            "previsto − observado": (m["taxa_mau_prevista_oot"] - m["taxa_mau_observada_oot"])
            if {"taxa_mau_prevista_oot", "taxa_mau_observada_oot"} <= set(m) else None,
            "AUC treino": m.get("auc_treino"), "Brier": m.get("brier_oot"),
            "variáveis": int(float(v["n_variaveis"])) if v.get("n_variaveis") else None,
            "algoritmo": algoritmo.get(v["algoritmo"].split(" ")[0], v["algoritmo"]),
            "o que mudou": v["variante_descricao"] or "—",
        })
    return pd.DataFrame(linhas)


def avaliar_no_gate(versoes_alvo: list) -> None:
    """Roda o Gate SEM promover (scripts/avaliar_candidata.py) em cada versão. O champion não muda."""
    mensagens, saidas = [], []
    barra = st.progress(0.0, text="Rodando o Gate...")
    for i, versao in enumerate(versoes_alvo, 1):
        barra.progress((i - 1) / len(versoes_alvo), text=f"Rodando o Gate na v{versao} ({i}/{len(versoes_alvo)})...")
        r = subprocess.run([p.format(versao=versao, modelo=CHAVE) for p in CMD_AVALIAR], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", cwd=RAIZ)
        ultima = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("Candidata v")), None)
        if r.returncode == 0 and ultima:
            mensagens.append(("success" if ultima.endswith("passou") else "warning", ultima))
        else:
            mensagens.append(("error", f"v{versao}: a avaliação deu erro (veja a saída)."))
        saidas.append(f"===== v{versao} =====\n" + (r.stdout + r.stderr)[-2500:])
    barra.empty()
    ler_registro.clear()
    st.session_state.resultado_mlflow = {"saida": "\n\n".join(saidas), "mensagens": mensagens}


def comportamento_por_versao(log: pd.DataFrame) -> pd.DataFrame:
    """Como cada versão decidiu em produção, a partir do log de decisões."""
    if log.empty:
        return pd.DataFrame()
    log = log.assign(quando=pd.to_datetime(log["ts_utc"], utc=True).dt.tz_convert("America/Sao_Paulo"),
                     aprovado=log["decisao"] == APROVADO)
    linhas = []
    for v, g in log.groupby("versao_modelo"):
        aprov = g[g["aprovado"]]
        linha = {"versão": f"v{v}", "decisões": len(g), TXT["taxa_positiva"].lower(): g["aprovado"].mean(),
                 "risco médio previsto": g["p_mau"].mean()}
        if COM_LIMITE:
            linha["limite médio (aprovados)"] = aprov["limite_liberado"].mean() if len(aprov) else None
            if "parcela_liberada" in g:
                linha["parcela média (aprovados)"] = aprov["parcela_liberada"].dropna().mean() if len(aprov) else None
        linha.update({"primeira decisão": data_br(g["quando"].min()), "última decisão": data_br(g["quando"].max())})
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("versão", key=lambda c: c.str[1:].astype(int), ascending=False)


def ler_alertas(n: int = 10) -> pd.DataFrame:
    """Últimos alertas DO MODELO ESCOLHIDO (alertas antigos, sem o campo modelo, contam como CDC)."""
    if not CAMINHO_ALERTAS.exists():
        return pd.DataFrame()
    linhas = [json.loads(l) for l in CAMINHO_ALERTAS.read_text(encoding="utf-8").splitlines() if l.strip()]
    linhas = [l for l in linhas if (l.get("modelo") or MODELO_LEGADO) == MODELO]
    return pd.DataFrame(linhas[-n:][::-1])


# ------------------------- ABA 1: SIMULAÇÃO -------------------------
def _formulario_cdc():
    """Formulário do CDC Energia: 4 dados do cliente + conta de energia já preenchida."""
    with st.form("pedido_cdc"):
        c1, c2, c3, c4 = st.columns(4)
        idade = c1.number_input("Idade", 18, 90, 40)
        renda = c2.number_input("Renda mensal (R$)", 500, 50_000, 3_000, 100)
        valor = c3.number_input("Valor pedido (R$)", 100, 50_000, 2_000, 100)
        prazo = c4.selectbox("Prazo (meses)", [6, 12, 18, 24, 36], index=1)
        with st.expander("Dados da conta de energia (já preenchidos)"):
            d1, d2, d3 = st.columns(3)
            fatura = d1.number_input("Fatura média (R$)", 30.0, 2_000.0, PADRAO_CONTA["valor_medio_fatura"], 10.0)
            meses_conta = d2.number_input("Meses como titular", 0, 600, PADRAO_CONTA["meses_titular_conta"])
            atrasos = d3.number_input("Atrasos na fatura (12 meses)", 0, 12, PADRAO_CONTA["atrasos_fatura_12m"])
        if not st.form_submit_button("Solicitar crédito", disabled=not api_ok):
            return None
    score = consultar_bureau()
    dados = montar_pedido(idade, renda, valor, prazo, score, fatura, meses_conta, atrasos)
    nota = (f"score do bureau (simulado): {score} · parcela do valor pedido = "
            f"{pct(dados['parcela_sobre_renda'])} da renda · parcela calculada sem juros (simplificação da demo)")
    return dados, nota


def _formulario_fraude():
    """Formulário da fraude: dados do pedido + sinais do aparelho e do comportamento (vêm do app, não do vendedor)."""
    with st.form("pedido_fraude"):
        c1, c2, c3 = st.columns(3)
        idade = c1.number_input("Idade", 18, 90, 40)
        renda = c2.number_input("Renda mensal (R$)", 500, 50_000, 3_000, 100)
        valor = c3.number_input("Valor pedido (R$)", 100, 50_000, 2_000, 100)
        st.markdown("**Sinais do pedido** (na vida real vêm do app e do antifraude do aparelho)")
        s1, s2, s3 = st.columns(3)
        dispositivo = s1.checkbox("Aparelho nunca visto para este CPF")
        madrugada = s2.checkbox("Pedido de madrugada (0h às 5h)")
        divergencia = s3.checkbox("Endereço diferente do da conta de energia")
        s4, s5, s6 = st.columns(3)
        tentativas = s4.number_input("Pedidos do mesmo CPF nas últimas 24 h", 0, 20, 0)
        dias_troca = s5.number_input("Dias desde a troca do telefone", 0, 3000, 300)
        meses_conta = s6.number_input("Meses como titular da conta", 0, 600, 40)
        if not st.form_submit_button("Enviar solicitação", disabled=not api_ok):
            return None
    score = consultar_bureau()
    dados = montar_pedido_fraude(idade, renda, valor, score, meses_conta, dias_troca, tentativas,
                                 dispositivo, divergencia, madrugada)
    return dados, f"score do bureau (simulado): {score} · valor pedido = {dec(dados['valor_sobre_renda'], 2)} x a renda"


def _formulario_automatico():
    """Modelo novo sem tela própria: um campo por variável da assinatura do champion, com a mediana do treino."""
    try:
        versoes_reg, champ_reg = ler_registro(MODELO, ALIAS)
        entradas = detalhes_versao(MODELO, champ_reg)["entradas"] if champ_reg else []
    except Exception:
        entradas = []
    if not entradas:
        st.info("Sem champion com assinatura no MLflow: não dá para montar o formulário deste modelo.")
        return None
    ref = ler_referencia(champ_reg)
    with st.form("pedido_auto"):
        st.caption("Formulário automático: um campo por variável do modelo (valor inicial = mediana do treino).")
        cols, dados = st.columns(4), {}
        for i, e in enumerate(entradas):
            ini = float(ref[e["name"]].median()) if ref is not None and e["name"] in ref else 0.0
            dados[e["name"]] = cols[i % 4].number_input(e["name"], value=ini)
        if not st.form_submit_button("Enviar", disabled=not api_ok):
            return None
    return {k: float(v) for k, v in dados.items()}, "formulário automático"


FORMULARIOS = {"cdc_energia": _formulario_cdc, "fraude_solicitacao": _formulario_fraude}

aba_sim, aba_ml, aba_mon = st.tabs(["Simulação", "Modelos (MLflow)", "Monitoramento"])

with aba_sim:
    comando_api = "scripts/iniciar_api.ps1" + ("" if CHAVE == chave_padrao() else f" -Modelo {CHAVE}")
    try:
        saude = requests.get(f"{API}/saude", timeout=3).json()
        api_ok = saude.get("modelo", MODELO_LEGADO) == MODELO
        if api_ok:
            st.success(f"API de {INFO['titulo']} no ar ({API}) · modelo v{saude['versao_modelo']} · "
                       f"política {saude['versao_politica']}")
        else:
            st.error(f"Em {API} está rodando outro modelo ({saude.get('modelo')}). Pare essa API e suba a deste "
                     f"modelo: {comando_api}")
    except Exception:
        saude = {}
        st.error(f"API de {INFO['titulo']} fora do ar ({API}). Em outra janela, na raiz do projeto: {comando_api}")
        api_ok = False

    resultado = FORMULARIOS.get(CHAVE, _formulario_automatico)()
    if resultado:
        dados, nota = resultado
        res = pedir_decisao(dados)
        st.session_state.historico.append(res)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(TXT["risco"], pct(res["p_mau"]))
        m2.metric("Decisão", res["decisao"])
        if COM_LIMITE:
            valor = dados["valor_solicitado"]
            m3.metric("Limite liberado", reais(res["limite_liberado"]))
            if 0 < res["limite_liberado"] < valor:
                m3.caption(f"Pedido: {reais(valor)} · liberado {pct(res['limite_liberado'] / valor, 0)} do valor")
            parcela = res.get("parcela_liberada")
            m4.metric("Parcela", f"{dados.get('prazo_meses', 0):.0f}x {reais(parcela)}" if parcela else "—")
        else:
            m3.metric("Motivo", res["motivo"])
            m4.metric("Valor pedido", reais(dados["valor_solicitado"]) if "valor_solicitado" in dados else "—")
            m4.caption("Este modelo não decide valor: quem segue vai para a análise de crédito.")
        m5.metric("Versão do modelo", f"v{res['versao_modelo']}")
        st.caption(f"Motivo: {res['motivo']} · {nota}")

    historico = [h for h in st.session_state.historico if h.get("_chave", chave_padrao()) == CHAVE]
    if historico:
        hist = pd.DataFrame(historico)
        st.subheader("Histórico da sessão")
        resumo = hist.groupby("versao_modelo").agg(pedidos=("p_mau", "size"), p_mau_media=("p_mau", "mean"))
        decisoes = pd.crosstab(hist["versao_modelo"], hist["decisao"], normalize="index")
        st.dataframe(resumo.join(decisoes).style.format(
            {"p_mau_media": pct, **{c: (lambda v: pct(v, 0)) for c in decisoes.columns}}))
        if CHAVE == "cdc_energia":
            if "parcela_liberada" not in hist:
                hist["parcela_liberada"] = None
            colunas = ["versao_modelo", "decisao", "motivo", "p_mau", "valor_solicitado", "limite_liberado",
                       "prazo_meses", "parcela_liberada", "idade", "renda_mil", "score_externo", "parcela_sobre_renda"]
            st.dataframe(hist[colunas].iloc[::-1].style.format(
                {"p_mau": pct, "valor_solicitado": reais, "limite_liberado": reais, "parcela_sobre_renda": pct,
                 "parcela_liberada": reais, "renda_mil": lambda v: reais(v * 1000),
                 "prazo_meses": "{:.0f}", "idade": "{:.0f}", "score_externo": "{:.0f}"}, na_rep="—")
                         .relabel_index(["versão", "decisão", "motivo", "risco (p_mau)", "valor pedido",
                                         "limite liberado", "prazo", "parcela", "idade", "renda", "score externo",
                                         "parcela/renda"], axis=1),
                         width="stretch")
        else:
            fora = {"_chave", "modelo", "versao_politica", "limite_liberado", "parcela_liberada"}
            colunas = ["versao_modelo", "decisao", "motivo", "p_mau"] + \
                      [c for c in hist.columns if c not in fora and c not in ("versao_modelo", "decisao", "motivo", "p_mau")]
            st.dataframe(hist[colunas].iloc[::-1].style.format({"p_mau": pct}, na_rep="—")
                         .relabel_index(["versão", "decisão", "motivo", TXT["risco"].lower()] + colunas[4:], axis=1),
                         width="stretch")
        if st.button("Limpar histórico"):
            st.session_state.historico = [h for h in st.session_state.historico
                                          if h.get("_chave", chave_padrao()) != CHAVE]
            st.rerun()

# ------------------------- ABA 2: MLFLOW -------------------------
with aba_ml:
    try:
        versoes, champ = ler_registro(MODELO, ALIAS)
    except Exception as e:
        st.error(f"Não consegui ler o MLflow em {MLFLOW_URI}: {e}")
        versoes, champ = [], None
    por_versao = {v["versao"]: v for v in versoes}

    # Resultado da última ação (promoção ou rollback), feita pela janela de confirmação.
    if "resultado_mlflow" in st.session_state:
        res_acao = st.session_state.pop("resultado_mlflow")
        for tipo, msg in res_acao["mensagens"]:
            getattr(st, tipo)(msg)
        with st.expander("Ver a saída do script"):
            st.code(res_acao["saida"])

    # 1) CHAMPION ATUAL
    st.subheader(f"{INFO['titulo']} · `{MODELO}`")
    if champ and champ in por_versao:
        vc = por_versao[champ]
        desde, quem_entrou, como = entrada_do_champion(vc)
        m = vc["metricas"]
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("⭐ Champion em produção", f"v{champ}")
            c2.metric("No ar desde", data_br(desde) if desde is not None else "—")
            c2.caption(f"{tempo_desde(desde)} · por {como}" if desde is not None else "")
            c3.metric("Aprovado por", quem_entrou or "—")
            c4.metric("AUC (fora do tempo)", dec(m["auc_oot"]) if "auc_oot" in m else "—")
            c5.metric("KS (fora do tempo)", dec(m["ks_oot"]) if "ks_oot" in m else "—")
    else:
        st.warning("Nenhuma versão marcada como champion no MLflow.")

    pendentes = [v for v in versoes if situacao(v, champ).startswith("⏳")]
    for v in pendentes:
        origem = (f"criada pelo retreino em {data_br(quando(v['tags'].get('retreino_em')))}"
                  if v["tags"].get("retreino_em") else f"variante {v['variante']}")
        st.info(f"⏳ **Candidata v{v['versao']} aguardando aprovação**: {origem}, passou no Gate em "
                f"{data_br(quando(v['tags'].get('gate_avaliacao_em')))}. "
                "Para colocar em produção, use \"Promover uma versão\" abaixo.")

    # 2) TABELA ENXUTA
    st.markdown("**Versões**")
    linhas_v = []
    for v in versoes:
        m, t = v["metricas"], v["tags"]
        linhas_v.append({"versão": f"v{v['versao']}", "variante": v["variante"], "situação": situacao(v, champ),
                         "AUC": m.get("auc_oot"), "KS": m.get("ks_oot"), "Gini": m.get("gini_oot"),
                         "criada em": data_br(v["criada_em"].tz_convert("America/Sao_Paulo")),
                         "aprovada por": t.get("aprovado_por") or "—"})
    if linhas_v:
        st.session_state["_ordem_tabela_versoes"] = [v["versao"] for v in versoes]
        tabela = pd.DataFrame(linhas_v).style.format(
            {"AUC": lambda x: dec(x), "KS": lambda x: dec(x), "Gini": lambda x: dec(x)}, na_rep="—")
        try:      # clicar numa linha abre a ficha da versão
            st.dataframe(tabela, hide_index=True, width="stretch", key="tabela_versoes",
                         on_select=_abrir_ficha, selection_mode="single-row")
            st.caption("👆 Clique em uma linha para abrir a ficha completa da versão. "
                       "AUC, KS e Gini medidos fora do tempo, os mesmos que o Gate usa.")
        except TypeError:   # Streamlit antigo, sem seleção de linha: abre pela lista
            st.dataframe(tabela, hide_index=True, width="stretch")
            fv1, fv2 = st.columns([3, 1])
            ver = fv1.selectbox("Abrir a ficha da versão", [v["versao"] for v in versoes], format_func=lambda x: f"v{x}")
            if fv2.button("Abrir ficha", width="stretch"):
                st.session_state.ficha_versao = ver
        with st.expander("Ver todas as tags e métricas (tabela completa do MLflow)"):
            completa = pd.DataFrame([{"versão": int(v["versao"]), **{k: round(x, 4) for k, x in v["metricas"].items()},
                                      **v["tags"]} for v in versoes])
            st.dataframe(completa.fillna("—"), hide_index=True, width="stretch")

    # 2b) COMPARAR VERSÕES
    st.markdown("**Comparar versões**")
    com_metricas = [v["versao"] for v in versoes if "auc_oot" in v["metricas"]]
    escolhidas = st.multiselect("Versões para comparar", com_metricas, default=com_metricas,
                                format_func=lambda x: f"v{x}" + (" ⭐" if x == champ else ""))
    gate = ler_gate()
    if escolhidas:
        lado = tabela_lado_a_lado([por_versao[x] for x in escolhidas], champ, gate)
        st.dataframe(lado.style.format({c: (lambda x: dec(x)) for c in ("AUC treino", "AUC fora do tempo", "KS")} |
                                       {"treino − fora": lambda x: f"{x:+.3f}".replace(".", ","),
                                        "Brier": lambda x: dec(x, 4),
                                        "variáveis": lambda x: "—" if x is None or pd.isna(x) else f"{int(x)}",
                                        "previsto − observado": lambda x: pp(x)}, na_rep="—"),
                     hide_index=True, width="stretch",
                     column_config={"o que mudou": st.column_config.TextColumn(width="large")})
        st.caption("Tudo medido fora do tempo, menos \"AUC treino\". \"treino − fora\" alto = o modelo decorou o "
                   "treino. A coluna Gate mostra o último resultado (promoção ou avaliação sem promover).")

        # Avaliar no Gate SEM promover: preenche a coluna Gate e grava o relatório de cada versão no MLflow.
        sem_gate = [x for x in escolhidas if x != champ and resultado_gate(por_versao[x]["tags"]) == "não avaliada"]
        av1, av2 = st.columns([3, 1])
        para_avaliar = av1.multiselect("Rodar o Gate (só avaliar, sem promover) nas versões",
                                       [x for x in escolhidas if x != champ], default=sem_gate,
                                       placeholder="Escolha as versões",
                                       format_func=lambda x: f"v{x} · {por_versao[x]['variante']}")
        if av2.button("Avaliar no Gate", disabled=not para_avaliar, width="stretch"):
            avaliar_no_gate(para_avaliar)
            st.rerun()

        def _serie(chave):
            return pd.DataFrame([{"versao_lbl": f"v{x}", "valor": por_versao[x]["metricas"][chave],
                                  "papel": "champion" if x == champ else "outras versões"}
                                 for x in escolhidas if chave in por_versao[x]["metricas"]])
        auc_champ = por_versao[champ]["metricas"].get("auc_oot") if champ in por_versao else None
        piso = auc_champ - gate["tol_auc"] if auc_champ is not None and gate.get("tol_auc") is not None else None
        g1, g2, g3 = st.columns(3)
        with g1:
            st.altair_chart(grafico_metrica_versoes(_serie("auc_oot"), "AUC", gate.get("auc_min"), piso, legenda=True),
                            width="stretch")
        with g2:
            st.altair_chart(grafico_metrica_versoes(_serie("ks_oot"), "KS", gate.get("ks_min"), legenda=True),
                            width="stretch")
        with g3:
            gini_min = 2 * gate["auc_min"] - 1 if gate.get("auc_min") is not None else None   # Gini = 2·AUC − 1
            st.altair_chart(grafico_metrica_versoes(_serie("gini_oot"), "Gini", gini_min, legenda=True),
                            width="stretch")
        texto_gate = (f"Linhas vermelhas: mínimos do Gate {gate.get('versao') or ''} (config/{Path(INFO['gate']).name}). "
                      "Amarela: a candidata não pode ter AUC mais de "
                      f"{dec(gate['tol_auc'], 2)} abaixo do champion." if gate.get("tol_auc") is not None
                      else "Sem o arquivo do Gate, as linhas de mínimo não aparecem.")
        st.caption(texto_gate + " Métricas medidas fora do tempo (dados posteriores ao treino).")

        treino_oot = pd.DataFrame([{"versao_lbl": f"v{x}", "tipo": tipo, "valor": por_versao[x]["metricas"][chave]}
                                   for x in escolhidas
                                   for tipo, chave in [("no treino", "auc_treino"), ("fora do tempo", "auc_oot")]
                                   if chave in por_versao[x]["metricas"]])
        if not treino_oot.empty and treino_oot["tipo"].nunique() == 2:
            st.markdown("**Treino x fora do tempo: o modelo decorou?**")
            st.altair_chart(grafico_treino_x_oot(treino_oot), width="stretch")
            st.caption("Cada versão tem dois pontos: AUC no treino (azul) e fora do tempo (laranja). Quanto mais "
                       "longe um do outro, mais o modelo decorou o treino e mais deve piorar quando o público mudar."
                       + (f" O Gate deste modelo aceita até {dec(gate['sobreajuste_max'], 2)} de diferença."
                          if gate.get("sobreajuste_max") is not None else
                          " O Gate deste modelo não limita essa diferença."))

        calib = pd.DataFrame([{"versao_lbl": f"v{x}", "tipo": tipo, "valor": por_versao[x]["metricas"][chave]}
                              for x in escolhidas
                              for tipo, chave in [("prevista pelo modelo", "taxa_mau_prevista_oot"),
                                                  ("observada (real)", "taxa_mau_observada_oot")]
                              if chave in por_versao[x]["metricas"]])
        if not calib.empty:
            st.markdown(f"**Calibração: o modelo acerta o nível de {TXT['evento']}?**")
            st.altair_chart(grafico_calibracao(calib), width="stretch")
            if gate.get("dif_max") is not None:
                st.caption(f"Barras parecidas = modelo calibrado. O Gate aceita até {pp(gate['dif_max'])[1:]} de "
                           "diferença entre a taxa prevista e a observada.")

    st.markdown("**Como cada versão decidiu em produção**")
    comp = comportamento_por_versao(ler_decisoes())
    if comp.empty:
        st.caption("Ainda não há decisões no log.")
    else:
        fmt = {TXT["taxa_positiva"].lower(): lambda v: pct(v), "risco médio previsto": lambda v: pct(v),
               "limite médio (aprovados)": reais, "parcela média (aprovados)": reais,
               "decisões": lambda v: f"{v:,}".replace(",", ".")}
        st.dataframe(comp.style.format({k: f for k, f in fmt.items() if k in comp}, na_rep="—"),
                     hide_index=True, width="stretch")
        st.caption("Cuidado ao comparar: cada versão atendeu um público e um período diferentes. Uma diferença aqui "
                   "pode vir de quem chegou naquela época, e não do modelo. Para comparar modelos, use os gráficos acima.")

    # 3) HISTÓRICO DE MUDANÇAS
    st.markdown("**Histórico de mudanças**")
    hist = historico_de_mudancas(versoes)
    if hist.empty:
        st.caption("Nenhuma mudança registrada ainda.")
    else:
        hist_tela = hist.assign(quando=hist["quando"].map(data_br))
        st.dataframe(hist_tela, hide_index=True, width="stretch",
                     column_config={"detalhe": st.column_config.TextColumn(width="large")})
        st.caption("Montado a partir das tags de cada versão no MLflow. As tags guardam o ÚLTIMO evento de cada "
                   "tipo por versão: se a mesma versão for promovida duas vezes, fica só a mais recente.")

    st.divider()

    # 4) PROMOVER (com confirmação)
    st.subheader("Promover uma versão")
    candidatas = [v["versao"] for v in versoes if v["versao"] != champ]
    alvo = st.selectbox("Versão candidata", candidatas, format_func=lambda x: f"v{x} · {situacao(por_versao[x], champ)}") \
        if candidatas else None
    aprovador = st.text_input("Nome de quem aprova")
    if st.button("Rodar Gate e promover", disabled=not (alvo and aprovador.strip())):
        st.session_state.confirmar = {"tipo": "promover", "alvo": alvo, "aprovador": aprovador.strip(), "champ": champ}

    # 5) ROLLBACK (com confirmação)
    st.subheader("Rollback: voltar para uma versão anterior")
    st.caption("Use quando o champion atual der problema. Só aceita versões já aprovadas pelo Gate. "
               "Grava quem fez, quando, de qual versão saiu e o motivo.")
    aprovadas = [v["versao"] for v in versoes
                 if v["tags"].get("gate_testes") == "aprovado" and v["versao"] != champ]
    if not aprovadas:
        st.caption("Não há outra versão aprovada para onde voltar.")
    else:
        rb1, rb2 = st.columns([1, 2])
        destino = rb1.selectbox("Voltar para a versão", aprovadas, format_func=lambda x: f"v{x}")
        quem_rb = rb2.text_input("Quem autoriza o rollback", key="quem_rollback")
        motivo_rb = st.text_input("Motivo", key="motivo_rollback",
                                  placeholder="ex.: PSI em ação após a troca; taxa de aprovação caiu 40%")
        pode = len(quem_rb.strip()) >= 3 and len(motivo_rb.strip()) >= 5
        if not pode:
            st.caption("Preencha o nome (mín. 3 letras) e o motivo (mín. 5 letras).")
        if st.button(f"Fazer rollback para a v{destino}", disabled=not pode, type="primary"):
            st.session_state.confirmar = {"tipo": "rollback", "destino": destino, "quem": quem_rb.strip(),
                                          "motivo": motivo_rb.strip(), "champ": champ}

    # A janela de confirmação fica aberta enquanto houver um pedido pendente (confirmar ou cancelar o limpa).
    pedido = st.session_state.get("confirmar")
    if not pedido and st.session_state.get("ficha_versao") in por_versao:
        vf = st.session_state.ficha_versao
        ficha_versao(vf, champ, situacao(por_versao[vf], champ))
    if pedido and pedido["tipo"] == "promover":
        confirmar_promocao(pedido["alvo"], pedido["aprovador"], pedido["champ"])
    elif pedido and pedido["tipo"] == "rollback":
        confirmar_rollback(pedido["destino"], pedido["quem"], pedido["motivo"], pedido["champ"])

# ------------------------- ABA 3: MONITORAMENTO -------------------------
with aba_mon:
    st.caption(f"Compara os pedidos que estão chegando na API de {INFO['titulo']} (log de decisões) com os do treino "
               "(referência da versão). Usa o mesmo cálculo e os mesmos limites do scripts/monitorar.py "
               f"(config/{Path(INFO['monitoramento']).name}).")
    if comparar is None:
        st.error("Não encontrei src/monitoramento.py. A aba usa o mesmo cálculo do job de monitoramento.")
        st.stop()
    with open(INFO["monitoramento"], encoding="utf-8") as f:
        cfg_mon = yaml.safe_load(f)

    log = ler_decisoes()
    if log.empty:
        st.info(f"Ainda não há decisões de {INFO['titulo']} no log. Envie pedidos na aba Simulação.")
        st.stop()

    # Versão a monitorar: por padrão, a que respondeu por último.
    versoes_log = list(dict.fromkeys(log["versao_modelo"]))
    s1, s2 = st.columns([1, 2])
    versao_mon = s1.selectbox("Versão do modelo", versoes_log, index=versoes_log.index(log["versao_modelo"].iloc[-1]),
                              format_func=lambda v: f"v{v}")
    log_v = log[log["versao_modelo"] == versao_mon].copy()

    # Período analisado. "Tudo" é o padrão e bate com o scripts/monitorar.py, que olha todas as decisões
    # da versão. Os outros períodos servem para enxergar uma mudança recente sem a diluir no histórico.
    log_v["quando"] = pd.to_datetime(log_v["ts_utc"], utc=True).dt.tz_convert("America/Sao_Paulo")
    agora = pd.Timestamp.now(tz="America/Sao_Paulo")
    periodos = {"Tudo": None, "Hoje": agora.normalize(), "Últimos 7 dias": agora - pd.Timedelta(days=7),
                "Últimos 30 dias": agora - pd.Timedelta(days=30)}
    periodo = s2.radio("Período analisado", list(periodos), horizontal=True,
                       help="Tudo = mesmo recorte do job oficial de monitoramento. Períodos curtos mostram "
                            "uma mudança recente mais rápido, porque o histórico antigo não dilui o efeito.")
    if periodos[periodo] is not None:
        log_v = log_v[log_v["quando"] >= periodos[periodo]]
    if log_v.empty:
        st.info(f"Nenhuma decisão da v{versao_mon} no período '{periodo}'.")
        st.stop()
    fmt_data = "%d/%m %H:%M"
    st.caption(f"Analisando {len(log_v):,} decisões da v{versao_mon}".replace(",", ".") +
               f", de {log_v['quando'].min():{fmt_data}} a {log_v['quando'].max():{fmt_data}} (horário de Brasília).")

    ref = ler_referencia(versao_mon)
    if ref is None:
        st.warning(f"Falta a referência da v{versao_mon} (arquivo {caminho_referencia(versao_mon).name}).")
        if st.button(f"Gerar referência da v{versao_mon}"):
            r = subprocess.run([sys.executable, "scripts/gerar_referencia.py", versao_mon, "--modelo", CHAVE],
                               capture_output=True,
                               text=True, encoding="utf-8", errors="replace", cwd=RAIZ)
            st.code((r.stdout + r.stderr)[-3000:] or "(sem saída)")
            if r.returncode == 0:
                st.rerun()
        st.stop()

    # Simular o público: normal (parecido com o treino) ou em crise (renda menor, mais atrasos, score pior).
    st.markdown("**Simular clientes chegando**")
    b1, b2, _ = st.columns([1, 1, 2])
    api_ligada = api_ok and str(saude.get("versao_modelo")) == versao_mon
    if b1.button("Enviar 1000 pedidos · público normal", disabled=not api_ligada):
        enviar_lote(pedidos_da_referencia(ref, 1000))
        st.rerun()
    if b2.button(f"Enviar 1000 pedidos · {TXT['publico_ruim']}", disabled=not api_ligada):
        enviar_lote(pedidos_da_referencia(ref, 1000, crise=True))
        st.rerun()
    if not api_ligada:
        st.caption("Para enviar pedidos, a API precisa estar no ar respondendo com esta versão.")

    # O mesmo preparo do monitorar.py: abre a entrada (JSON) em colunas e junta com o resultado.
    features = features_da_referencia(ref)
    coluna_entrada = "entrada_json" if "entrada_json" in log_v else "entrada"
    entradas = pd.DataFrame([json.loads(s) for s in log_v[coluna_entrada]])
    atual = pd.concat([entradas[features].reset_index(drop=True),
                       log_v[list(COLUNAS_RESULTADO)].reset_index(drop=True)], axis=1)
    r = comparar(ref, atual, features, cfg_mon, aprovado=APROVADO, com_limite=COM_LIMITE)

    st.divider()
    st.subheader(f"Status geral da v{versao_mon}: {STATUS[r['status_geral']]}")
    if r["status_geral"] == "insuficiente":
        faltam = cfg_mon["minimo_decisoes"] - r["n_decisoes"]
        st.info(f"O monitor só opina a partir de {cfg_mon['minimo_decisoes']} decisões, para não dar alarme "
                f"falso por acaso. Faltam {faltam}.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Decisões analisadas", r["n_decisoes"])
    # "Quanto mudou", em linguagem de negócio: risco médio previsto e peso das faixas de maior risco.
    dist = distribuicao_por_faixa(ref["p_mau"], atual["p_mau"], cfg_mon["psi"]["faixas"])
    risco_ref, risco_atu = float(ref["p_mau"].mean()), float(atual["p_mau"].mean())
    topo_ref, topo_atu = dist.iloc[-3:].sum()                 # 3 faixas de maior risco
    k2.metric("PSI do score", dec(r["psi_score"]["valor"]), pp(risco_atu - risco_ref) + " no risco médio",
              delta_color="inverse")                           # risco subindo = vermelho
    k2.caption(f"{STATUS[r['psi_score']['status']]} · {LEITURA[r['psi_score']['status']]}")
    st.caption(f"**Quanto mudou:** risco médio previsto foi de {pct(risco_ref)} no treino para {pct(risco_atu)} "
               f"agora ({pp(risco_atu - risco_ref)}). Clientes nas 3 faixas de maior risco: {pct(topo_ref)} no "
               f"treino, {pct(topo_atu)} agora ({pp(topo_atu - topo_ref)}).")
    k3.metric("Alertas de ação", r["alertas_acao"])
    k4.metric("Alertas de atenção", r["alertas_atencao"])

    # Régua de leitura: os limites vêm do YAML de monitoramento do modelo (os mesmos do job oficial).
    a, b = cfg_mon["psi"]["psi_atencao"], cfg_mon["psi"]["psi_acao"]
    na, nb = cfg_mon["negocio"]["variacao_atencao"], cfg_mon["negocio"]["variacao_acao"]
    st.markdown("**Como ler os status**")
    st.dataframe(pd.DataFrame([
        {"indicador": "PSI e CSI (estabilidade do público)", "🟢 ok": f"abaixo de {dec(a, 2)}",
         "🟡 atenção": f"de {dec(a, 2)} a {dec(b, 2)}", "🔴 ação": f"{dec(b, 2)} ou mais"},
        {"indicador": "Indicadores de negócio (variação vs. treino)", "🟢 ok": f"menos de ±{pct(na, 0)}",
         "🟡 atenção": f"de ±{pct(na, 0)} a ±{pct(nb, 0)}", "🔴 ação": f"±{pct(nb, 0)} ou mais"},
    ]), hide_index=True, width="stretch")
    st.caption("PSI e CSI são índices, não porcentagens: medem a distância entre o público de hoje e o do treino, "
               "e podem passar de 1. Os limites 0,10 e 0,25 são a convenção do mercado de crédito.")

    # 0) Quando mudou: PSI por período, sobre as faixas do YAML.
    st.markdown("**Quando o público mudou (PSI ao longo do tempo)**")
    granularidade = st.radio("Agrupar por", ["Dia", "Hora", "10 min"], horizontal=True, key="granularidade",
                             help="Dia é o ritmo do monitoramento em produção. Hora e 10 min servem para a demo, "
                                  "quando tudo acontece no mesmo dia.")
    serie, pulados = serie_no_tempo(log_v, ref, cfg_mon, granularidade)
    if serie.empty:
        st.info(f"Nenhum período com pelo menos {cfg_mon['minimo_decisoes']} decisões ainda.")
    else:
        st.altair_chart(grafico_psi_no_tempo(serie, a, b, granularidade), width="stretch")
        if len(serie) == 1:
            st.caption("Só um período com dados suficientes até agora. A linha aparece a partir do segundo.")
    if pulados:
        st.caption(f"{pulados} período(s) com menos de {cfg_mon['minimo_decisoes']} decisões ficaram de fora "
                   "(com pouca gente, o PSI oscila por acaso).")

    # 1) Distribuição do risco: largura total, para os 20 rótulos respirarem.
    st.markdown("**Distribuição do risco: treino x produção**")
    st.altair_chart(grafico_distribuicao(dist), width="stretch")
    st.caption("No treino, cada faixa tem cerca de 10% dos clientes. Se a produção se acumula nas faixas "
               "da direita, está chegando gente mais arriscada.")
    with st.expander("Ver os números do gráfico"):
        st.dataframe(dist.style.format(lambda v: f"{v:.1%}".replace(".", ",")), width="stretch")

    # 2) Onde mudou: logo abaixo, continuando a leitura "mudou? -> onde?".
    st.markdown("**Onde o público mudou (CSI por variável)**")
    st.caption("O mesmo cálculo do PSI, feito para cada variável de entrada. A mais alta aparece primeiro.")
    linhas_csi = []
    for k, v in r["csi"].items():
        m_ref, m_atu = float(ref[k].mean()), float(atual[k].mean())
        linhas_csi.append({"variável": k, "CSI": v["valor"], "status": STATUS[v["status"]],
                           "leitura": LEITURA[v["status"]], "média no treino": m_ref, "média agora": m_atu,
                           "quanto mudou": (m_atu - m_ref) / m_ref if m_ref else float("nan")})
    csi = pd.DataFrame(linhas_csi).sort_values("CSI", ascending=False)
    st.altair_chart(grafico_csi(csi, a, b), width="stretch")
    with st.expander("Ver a tabela (CSI, status, médias e quanto mudou)"):
        st.dataframe(csi.style.format({"CSI": dec, "média no treino": lambda v: dec(v, 2),
                                       "média agora": lambda v: dec(v, 2),
                                       "quanto mudou": lambda v: f"{v:+.1%}".replace(".", ",")}, na_rep="—"),
                     hide_index=True, width="stretch")
    st.caption("\"Quanto mudou\" compara as MÉDIAS. O CSI olha a distribuição inteira, por isso uma variável "
               "pode ter CSI alto com a média quase igual (ex.: mais gente nas duas pontas).")

    # 3) Efeito no negócio: cada indicador no seu formato (%, R$), em padrão brasileiro.
    st.markdown("**Indicadores de negócio**")
    def _pct(v): return f"{v:.1%}".replace(".", ",")
    def _reais(v): return "R$ " + f"{v:,.0f}".replace(",", ".")
    formatos = {"taxa_aprovacao": (TXT["taxa_positiva"], _pct),
                "limite_medio_aprovados": (f"Limite médio dos {TXT['positivos']}", _reais),
                "p_mau_medio_aprovados": (f"{TXT['risco']} média dos {TXT['positivos']}", _pct)}
    linhas_neg = []
    for k, v in r["negocio"].items():
        nome, fmt = formatos.get(k, (k, lambda x: f"{x:,.3f}"))
        linhas_neg.append({"indicador": nome, "referência": fmt(v["referencia"]), "atual": fmt(v["atual"]),
                           "variação": f"{v['variacao_relativa']:+.1%}".replace(".", ","), "status": STATUS[v["status"]]})
    st.dataframe(pd.DataFrame(linhas_neg), hide_index=True, width="stretch")
    if not serie.empty:
        st.markdown(f"**{TXT['taxa_positiva']} ao longo do tempo**")
        aprov_ref = float((ref["decisao"] == APROVADO).mean())
        st.altair_chart(grafico_aprovacao_no_tempo(serie, aprov_ref, na, granularidade, TXT["taxa_positiva"]),
                        width="stretch")
        st.caption(f"Faixa verde = {TXT['taxa_positiva'].lower()} dentro de ±{pct(na, 0)} da do treino (status ok). "
                   "Fora dela, o indicador entra em atenção ou ação.")

    st.divider()
    st.markdown("**Alertas oficiais**")
    st.caption("A tela só mostra. Quem grava o alerta (alertas.log e aviso) é o job scripts/monitorar.py, "
               "que em produção roda agendado pelo orquestrador.")
    if st.button(f"Rodar o job de monitoramento agora (v{versao_mon})"):
        rj = subprocess.run([sys.executable, "scripts/monitorar.py", "--versao", versao_mon, "--modelo", CHAVE],
                            capture_output=True,
                            text=True, encoding="utf-8", errors="replace", cwd=RAIZ)
        st.code((rj.stdout + rj.stderr)[-4000:] or "(sem saída)")
    alertas = ler_alertas()
    if alertas.empty:
        st.caption("Nenhum alerta registrado ainda.")
    else:
        st.dataframe(alertas, hide_index=True, width="stretch")