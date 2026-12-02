"""Roda o gate (pytest gate/) contra uma versão do modelo. Usado por promover.py e avaliar_candidata.py.

PARA QUE SERVE ESTE ARQUIVO
    Os dois scripts precisam rodar exatamente o mesmo gate. Em vez de copiar o código, ele mora aqui.
    Rodar o gate NÃO altera nada no MLflow: quem grava tags depois é o script que chamou.
"""
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def rodar_gate(versao: str, mlflow_uri: str, modelo: str | None = None) -> tuple[bool, str]:
    """Executa o gate como processo separado. Devolve (passou, saída).

    Versão e modelo vão por variável de ambiente: VERSAO_CANDIDATA e MODELO (chave do catálogo). A base de teste
    também vai explícita (BASE_CSV), para um BASE_CSV de outro modelo esquecido no terminal não contaminar o gate.
    """
    sys.path.insert(0, str(RAIZ / "src"))
    from catalogo import modelo as info_modelo
    info = info_modelo(modelo)
    env = {**os.environ, "VERSAO_CANDIDATA": str(versao), "MLFLOW_URI": mlflow_uri, "MODELO": info["chave"],
           "BASE_CSV": str(info["base_csv"])}
    r = subprocess.run([sys.executable, "-m", "pytest", "gate", "-q", "-p", "no:cacheprovider"],
                       cwd=RAIZ, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0, r.stdout


def testes_que_falharam(saida: str) -> list[str]:
    """Nomes dos testes do gate que falharam, lidos do resumo do pytest (linhas 'FAILED gate/...::test_nome - ...').

    Serve para gravar, na versão do modelo, POR QUE o gate reprovou (e não só o fato de ter reprovado).
    Linhas 'ERROR' também contam: são testes que nem conseguiram rodar (ex.: base não encontrada).
    """
    nomes = []
    for linha in saida.splitlines():
        for prefixo in ("FAILED ", "ERROR "):
            if linha.startswith(prefixo) and "::" in linha:
                alvo = linha[len(prefixo):].split(" - ")[0]   # gate/test_gate_modelo.py::test_nome
                nome = alvo.split("::")[-1]
                nomes.append(nome if prefixo == "FAILED " else f"{nome} (erro)")
    return nomes


def base_existe(modelo: str | None = None) -> tuple[bool, str]:
    """O gate precisa da base de teste do modelo. Conferir ANTES evita reprovar uma versão por falta de arquivo."""
    sys.path.insert(0, str(RAIZ / "src"))
    from catalogo import modelo as info_modelo
    caminho = Path(info_modelo(modelo)["base_csv"])
    return caminho.exists(), str(caminho)


def anexar_texto_ao_run(cli, nome_modelo: str, versao: str, texto: str, nome_arquivo: str, pasta: str) -> None:
    """Anexa um texto (saída do gate, relatório) ao RUN que gerou a versão. Fica junto do modelo no MLflow."""
    import tempfile
    run_id = cli.get_model_version(nome_modelo, str(versao)).run_id
    with tempfile.TemporaryDirectory() as tmp:
        caminho = Path(tmp) / nome_arquivo
        caminho.write_text(texto, encoding="utf-8")
        cli.log_artifact(run_id, str(caminho), artifact_path=pasta)


def acrescentar_descricao(cli, nome_modelo: str, versao: str, linha: str) -> None:
    """Acrescenta uma linha à DESCRIÇÃO da versão (a coluna Description do MLflow), sem apagar o que já existe."""
    atual = (cli.get_model_version(nome_modelo, str(versao)).description or "").strip()
    cli.update_model_version(nome_modelo, str(versao), description=(atual + "\n\n" if atual else "") + linha)
