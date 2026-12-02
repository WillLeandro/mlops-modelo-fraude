# Etapa 0: ambiente e servidor MLflow

## O que é
O chão onde tudo roda: um ambiente Python isolado, a lista de dependências, uma regra do que **não** vai para o
Git e um servidor MLflow local.

## Os arquivos e para que servem

| Arquivo | Para que serve | O que acontece se faltar |
|---|---|---|
| `requirements.txt` | Lista exata de bibliotecas. Quem clonar o repositório instala o mesmo ambiente | "Na minha máquina funciona": cada um com uma versão e resultados diferentes |
| `.gitignore` | Diz ao Git o que **nunca** versionar (ambiente, bancos, dados, segredos) | Um `git add .` leva o ambiente inteiro, bancos e dados para o GitHub |
| `scripts/iniciar_mlflow.ps1` | Sobe o servidor MLflow sempre do mesmo jeito | Cada um sobe de um jeito, em uma pasta diferente, e o histórico se perde |
| `README.md` | Porta de entrada: o que é, como rodar | Ninguém sabe por onde começar |

## Por que assim (decisões e alternativas)

**Ambiente virtual (`python -m venv env`).** Isola as bibliotecas deste projeto das do resto da máquina.
Alternativa: instalar tudo no Python global. Descartada: um projeto estraga o outro e não dá para reproduzir.

**Versão fixa do MLflow (`mlflow==3.18.0`).** O MLflow muda comportamento entre versões (formato de modelo,
nomes de parâmetros). O CI e o seu notebook precisam ser idênticos.

**`.gitignore` antes do primeiro `git add`.** Se algo sensível entra num commit, ele fica no histórico para sempre,
mesmo depois de apagado. Por isso o `.gitignore` é o **primeiro** arquivo do repositório.

**Servidor MLflow em vez de pasta local.** Em produção, a modelagem registra e a plataforma lê, de máquinas
diferentes. Simular com servidor já nos força a pensar no MLflow como um serviço, com endereço.

**Pasta do MLflow fora do repositório e fora do OneDrive.** O MLflow guarda o histórico num banco SQLite.
O OneDrive sincroniza arquivos de banco enquanto eles são escritos e pode corrompê-los. E dados não são código:
não pertencem ao Git.

## Como rodar e testar

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
mlflow --version                  # deve mostrar 3.18.0
.\scripts\iniciar_mlflow.ps1      # deixe aberto
```
Abra `http://127.0.0.1:5001`. A tela do MLflow com "Experiments" mostra que o servidor está de pé.

**Armadilha no Windows.** Se você encerrar o servidor "na marra", processos filhos podem continuar segurando a
porta. O sintoma é rodar treino e ele cair no servidor antigo. Verifique com:
`Get-NetTCPConnection -LocalPort 5001`.

## Em produção
- O MLflow roda em um servidor da empresa (ou serviço gerenciado), com banco de verdade (Postgres, não SQLite)
  e arquivos em armazenamento de objetos (S3).
- Acesso controlado por login; a modelagem pode **escrever**, a plataforma lê e promove.
- As dependências vêm de um repositório interno de pacotes, e o ambiente é recriado automaticamente (CI).

## Perguntas de defesa
1. Por que o `.gitignore` é o primeiro arquivo e não o último?
2. Por que a plataforma e a modelagem não compartilham código, e sim o Registry?
3. O que se perde se o banco do MLflow ficar dentro do OneDrive?
