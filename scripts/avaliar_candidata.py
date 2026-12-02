"""Avalia uma versão CANDIDATA sem promovê-la: roda o gate, compara com o champion e gera um relatório.

PARA QUE SERVE ESTE ARQUIVO
    É o "modo avaliação" do gate. O promover.py avalia E promove no mesmo passo; este script só AVALIA, para que
    uma pessoa leia o resultado e decida depois. Ele faz três coisas:
      1. roda o gate na candidata (o mesmo código do promover.py);
      2. compara as métricas de treino da candidata com as do champion atual;
      3. roda a simulação da política com a candidata (efeito no negócio).
    O relatório vai para relatorios/candidata_v<N>.md e o resultado fica em tags da versão no MLflow.

TAGS (propositalmente DIFERENTES das do promover.py)
    gate_avaliacao = passou | reprovou      e      gate_avaliacao_em
    A tag gate_testes=aprovado é reservada para quem passou pelo promover.py COM aprovador. O rollback só aceita
    versões com essa tag, então uma avaliação automática nunca pode virar destino de rollback por engano.

COMO RODAR (MLflow de pé)
    python scripts/avaliar_candidata.py 5
"""
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from catalogo import modelo as info_modelo  # noqa: E402
from gate_runner import (acrescentar_descricao, anexar_texto_ao_run, base_existe, rodar_gate,  # noqa: E402
                         testes_que_falharam)

MLFLOW_URI = os.getenv("MLFLOW_URI", "http://127.0.0.1:5001")
# Métricas de treino (fora do tempo) que entram na comparação. "melhor" diz o que é uma melhora.
COMPARAR = [("auc_oot", "maior"), ("ks_oot", "maior"), ("brier_oot", "menor"),
            ("taxa_mau_prevista_oot", None), ("taxa_mau_observada_oot", None)]


def tabela_comparacao(cli: MlflowClient, nome: str, candidata: str, champion: str | None) -> str:
    """Tabela em Markdown: métrica, champion, candidata e a diferença."""
    mc = cli.get_run(cli.get_model_version(nome, candidata).run_id).data.metrics
    mh = cli.get_run(cli.get_model_version(nome, champion).run_id).data.metrics if champion else {}
    def fmt(x):                                   # versão sem alguma métrica (ex.: modelo de demonstração) mostra "-"
        return f"{x:.4f}" if x is not None else "-"

    linhas = ["| Métrica | Champion | Candidata | Diferença |", "| --- | --- | --- | --- |"]
    for chave, _ in COMPARAR:
        c, h = mc.get(chave), mh.get(chave)
        dif = f"{c - h:+.4f}" if (c is not None and h is not None) else "-"
        linhas.append(f"| {chave} | {fmt(h)} | {fmt(c)} | {dif} |")
    return "\n".join(linhas)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("versao")
    ap.add_argument("--modelo", help="chave do modelo em config/modelos.yaml (padrão: o modelo padrão do catálogo)")
    args = ap.parse_args()
    versao = args.versao
    info = info_modelo(args.modelo)
    nome, alias = info["nome_registro"], info["alias"]
    mlflow.set_tracking_uri(MLFLOW_URI)
    cli = MlflowClient()
    try:
        champion = cli.get_model_version_by_alias(nome, alias).version
    except Exception:
        champion = None

    # A versão precisa existir. Sem isso o erro aparece só no meio do gate, longo e confuso.
    existentes = sorted(int(v.version) for v in cli.search_model_versions(f"name='{nome}'"))
    if int(versao) not in existentes:
        print(f"A versao {versao} nao existe para '{nome}'. Versoes existentes: {', '.join(map(str, existentes)) or 'nenhuma'}.")
        print("Dica: se esperava uma candidata de retreino, a rotina pode ter decidido NAO retreinar (veja a ultima linha 'Retreino:').")
        return 2

    ok, caminho_base = base_existe(info["chave"])
    if not ok:
        print(f"Nao achei a base de teste do modelo em: {caminho_base}. Nada foi gravado no MLflow.")
        return 2

    print(f"Avaliando a candidata v{versao} de {nome} (champion atual: {champion or 'nenhum'}) ...")
    passou, saida_gate = rodar_gate(versao, MLFLOW_URI, info["chave"])

    # Simulação da política com a candidata: o que mudaria para o negócio.
    env = {**os.environ, "MLFLOW_URI": MLFLOW_URI, "PYTHONUTF8": "1"}
    sim = subprocess.run([sys.executable, str(RAIZ / "scripts" / "simular_politica.py"), versao,
                          "--modelo", info["chave"]],
                         cwd=RAIZ, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    saida_sim = sim.stdout if sim.returncode == 0 else f"(simulação indisponível: {sim.stderr[-300:]})"

    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    resultado = "passou" if passou else "reprovou"
    cli.set_model_version_tag(nome, versao, "gate_avaliacao", resultado)
    cli.set_model_version_tag(nome, versao, "gate_avaliacao_em", agora)

    relatorio = (f"# Candidata v{versao}: gate {resultado}\n\nGerado em {agora}. Champion atual: v{champion or '-'}.\n\n"
                 f"## Métricas de treino (fora do tempo)\n\n{tabela_comparacao(cli, nome, versao, champion)}\n\n"
                 f"## Simulação da política com a candidata\n\n```\n{saida_sim}\n```\n\n"
                 f"## Saída do gate\n\n```\n{saida_gate[-2500:]}\n```\n\n"
                 f"## Próximo passo\n\nUma pessoa de Políticas lê este relatório e decide. Para promover:\n"
                 f"`python scripts/promover.py {versao} \"<nome do aprovador>\" --modelo {info['chave']}`\n")
    pasta = RAIZ / "relatorios"
    pasta.mkdir(exist_ok=True)
    caminho = pasta / f"candidata_v{versao}.md"
    caminho.write_text(relatorio, encoding="utf-8")

    # O relatório e o MOTIVO também ficam no MLflow, para quem abrir a versão lá encontrar tudo em um lugar só.
    falhas = [] if passou else testes_que_falharam(saida_gate)
    if falhas:
        cli.set_model_version_tag(nome, versao, "gate_falhou_em", ", ".join(falhas)[:500])
    anexar_texto_ao_run(cli, nome, versao, relatorio, caminho.name, "relatorios")
    motivo = cli.get_model_version(nome, versao).tags.get("retreino_motivo", "avaliacao manual")
    acrescentar_descricao(cli, nome, versao,
                          f"Candidata avaliada em {agora}. Motivo: {motivo}. Gate: {resultado}"
                          f"{' (falhou em: ' + ', '.join(falhas) + ')' if falhas else ''}. "
                          f"Relatorio anexado ao run (pasta relatorios) e em {caminho.name}.")
    print(f"Relatorio: {caminho}")
    print(f"Candidata v{versao}: gate {resultado}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
