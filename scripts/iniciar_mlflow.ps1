# Sobe o servidor MLflow DESTE projeto didático.
#
# Por que um servidor e não só "mlflow.set_tracking_uri('./mlruns')"?
#   Porque em produção o MLflow é um serviço compartilhado: a modelagem REGISTRA nele e a plataforma LÊ dele,
#   de máquinas diferentes. Subir um servidor desde já nos obriga a tratar o MLflow como serviço (URI, porta).
#
# Duas "gavetas" do MLflow:
#   backend-store    = banco (SQLite aqui) com experimentos, parâmetros, métricas, versões e aliases
#   artifacts        = arquivos pesados (o modelo serializado, a ficha, gráficos) numa pasta
#
# Escolhas deste script:
#   - pasta fora do repositório e fora do OneDrive: o OneDrive sincroniza arquivos de banco e corrompe o SQLite.
#     Dados NÃO são código, então também não ficam no Git.
#   - porta 5001: a 5000 pode estar ocupada pelo servidor do MVP anterior. Assim os dois convivem.
#   - 127.0.0.1: só aceita conexões da própria máquina (ninguém na rede enxerga o servidor).

$pasta = Join-Path $HOME "mlflow-didatico"
New-Item -ItemType Directory -Force -Path $pasta | Out-Null
Set-Location $pasta

Write-Host "MLflow didatico em http://127.0.0.1:5001  (dados em $pasta)"
Write-Host "Deixe esta janela ABERTA. Ctrl+C para parar."

mlflow server `
  --backend-store-uri "sqlite:///mlflow.db" `
  --artifacts-destination "./mlartifacts" `
  --host 127.0.0.1 `
  --port 5001
