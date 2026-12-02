"""Monitora a carteira em produção: compara as decisões da API com a referência do modelo.

PARA QUE SERVE ESTE ARQUIVO
    Lê o banco de decisões (decisoes.db), compara com a referência da versão do modelo que tomou essas
    decisões (src/monitoramento.py faz as contas) e gera:
        - um resumo no terminal (a última linha "Status: ..." é lida pelo orquestrador na etapa 7);
        - um relatório HTML (relatorio_monitoramento_<rotulo>.html) para abrir no navegador.

COMO RODAR (todos aceitam --modelo <chave do catálogo>; sem ele, o modelo padrão, CDC)
    python scripts/gerar_referencia.py                 # uma vez por versão de modelo
    python scripts/enviar_pedidos.py 200               # tráfego normal
    python scripts/monitorar.py                        # deve dar ok
    python scripts/enviar_pedidos.py 200 --deriva      # carteira piorando
    python scripts/monitorar.py --ultimas 200          # janela: só as 200 decisões mais recentes (a deriva)
    python scripts/monitorar.py --modelo fraude_solicitacao
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from alertas import deve_alertar, emitir_alerta  # noqa: E402
from catalogo import caminho_referencia, modelo as info_modelo  # noqa: E402
from monitoramento import comparar  # noqa: E402
from politica import rotulos, tem_limite  # noqa: E402
from registro_decisoes import ler_decisoes  # noqa: E402

CAMINHO_DB = os.getenv("DB_DECISOES", str(RAIZ / "decisoes.db"))
COR = {"ok": "#2e9e6b", "atencao": "#e0a526", "acao": "#d6453d", "insuficiente": "#8a8a8a"}


def tabela_html(titulo, linhas, colunas):
    cab = "".join(f"<th>{c}</th>" for c in colunas)
    corpo = ""
    for l in linhas:
        st = l[-1]
        celulas = "".join(f"<td>{c}</td>" for c in l[:-1]) + f'<td style="color:{COR[st]};font-weight:700">{st}</td>'
        corpo += f"<tr>{celulas}</tr>"
    return f"<h2>{titulo}</h2><table><tr>{cab}</tr>{corpo}</table>"


def montar_html(r, versao, pol_versao, rotulo, titulo="CDC Energia"):
    partes = [f"<h1>Monitoramento {titulo} (fictício)</h1><p>Modelo v{versao} | política {pol_versao} | "
              f"{r['n_decisoes']} decisões | gerado em {rotulo}</p>",
              f'<p style="font-size:20px">Status geral: <b style="color:{COR[r["status_geral"]]}">{r["status_geral"]}</b> '
              f'({r["alertas_acao"]} alerta(s) de ação, {r["alertas_atencao"]} de atenção)</p>']
    if r["status_geral"] != "insuficiente":
        partes.append(tabela_html("Estabilidade do score (PSI)", [[f"{r['psi_score']['valor']:.3f}", r["psi_score"]["status"]]],
                                  ["PSI", "status"]))
        csi = sorted(r["csi"].items(), key=lambda kv: -kv[1]["valor"])
        partes.append(tabela_html("Estabilidade por variável (CSI), da que mais mudou para a que menos",
                                  [[k, f"{v['valor']:.3f}", v["status"]] for k, v in csi], ["variável", "CSI", "status"]))
        partes.append(tabela_html("Indicadores de negócio",
                                  [[k, f"{v['referencia']:.4f}", f"{v['atual']:.4f}", f"{v['variacao_relativa']:+.1%}", v["status"]]
                                   for k, v in r["negocio"].items()],
                                  ["indicador", "referência", "atual", "variação", "status"]))
    css = ("body{font-family:Inter,Arial,sans-serif;max-width:900px;margin:30px auto;color:#12202F}"
           "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px 10px;text-align:left}")
    return f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(partes)}</body></html>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versao", help="versão do modelo a monitorar (padrão: a mais recente no log)")
    ap.add_argument("--ultimas", type=int, help="olha só as N decisões mais recentes (janela); padrão: todo o log")
    ap.add_argument("--rotulo", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()

    info = info_modelo(args.modelo)
    cfg = yaml.safe_load(open(info["monitoramento"], encoding="utf-8"))
    pol = yaml.safe_load(open(info["politica"], encoding="utf-8"))
    nome = info["nome_registro"]

    log = ler_decisoes(CAMINHO_DB, modelo=nome) if Path(CAMINHO_DB).exists() else pd.DataFrame()
    if log.empty:
        print(f"Sem decisoes de {nome} no log. Envie pedidos para a API desse modelo primeiro.")
        sys.exit(1)
    versao = args.versao or str(log.versao_modelo.iloc[-1])        # decisões da última versão que respondeu
    log = log[log.versao_modelo == versao]
    if args.ultimas:
        log = log.tail(args.ultimas)        # janela: em produção, algo como "últimos 7 dias"

    ref_path = caminho_referencia(info["chave"], versao)
    if not ref_path.exists():
        print(f"Falta a referencia da v{versao}. Rode: python scripts/gerar_referencia.py {versao} --modelo {info['chave']}")
        sys.exit(1)
    ref = pd.read_csv(ref_path)
    features = [c for c in ref.columns if c not in ("p_mau", "decisao", "limite_liberado")]

    # A entrada de cada decisão está em JSON; abrimos em colunas para comparar variável a variável.
    entradas = pd.DataFrame([json.loads(s) for s in log.entrada_json])
    atual = pd.concat([entradas[features].reset_index(drop=True),
                       log[["p_mau", "decisao", "limite_liberado"]].reset_index(drop=True)], axis=1)

    r = comparar(ref, atual, features, cfg, aprovado=rotulos(pol)["aprovado"], com_limite=tem_limite(pol))
    if r["status_geral"] == "insuficiente":
        print(f"Poucas decisoes ({r['n_decisoes']} < {cfg['minimo_decisoes']}): monitor ainda nao opina.")
    else:
        print(f"PSI do score: {r['psi_score']['valor']:.3f} ({r['psi_score']['status']})")
        for k, v in sorted(r["csi"].items(), key=lambda kv: -kv[1]["valor"])[:5]:
            print(f"  CSI {k:<22} {v['valor']:.3f} ({v['status']})")
        for k, v in r["negocio"].items():
            print(f"  {k:<24} ref {v['referencia']:.4f} -> atual {v['atual']:.4f} ({v['variacao_relativa']:+.1%}, {v['status']})")

    html = RAIZ / f"relatorio_monitoramento_{info['chave']}_{args.rotulo}.html"
    html.write_text(montar_html(r, versao, pol["politica"]["versao"], args.rotulo, info["titulo"]), encoding="utf-8")
    print(f"Relatorio: {html.name}")
    if deve_alertar(r["status_geral"], cfg):                 # status ruim vira ALERTA (alertas.log e webhook)
        emitir_alerta("monitoramento", r["status_geral"],
                      f"{r['alertas_acao']} alerta(s) de acao e {r['alertas_atencao']} de atencao em {r['n_decisoes']} decisoes. "
                      f"Relatorio: {html.name}", versao, modelo=nome)
        print("ALERTA emitido (ver alertas.log).")
    print(f"Status: {r['status_geral']} | {r['alertas_acao']} alerta(s) de acao, {r['alertas_atencao']} de atencao | "
          f"{r['n_decisoes']} decisoes | {nome} v{versao}")


if __name__ == "__main__":
    main()
