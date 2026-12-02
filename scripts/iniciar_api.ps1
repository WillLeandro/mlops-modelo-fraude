# Sobe a API de decisão de UM modelo do catálogo (config/modelos.yaml).
# Pré-requisitos: servidor MLflow de pé e o modelo com alias champion.
# Deixe esta janela ABERTA. Ctrl+C para parar. Para trocar de modelo: pare (Ctrl+C) e rode de novo.
#
#   .\scripts\iniciar_api.ps1                               # CDC Energia (porta 8000)
#   .\scripts\iniciar_api.ps1 -Modelo fraude_solicitacao    # Fraude (porta 8001), em OUTRA janela
param([string]$Modelo = "")
Set-Location (Split-Path -Parent $PSScriptRoot)          # vai para a raiz do repositório da plataforma
if (-not $env:SEGREDO_HASH) { $env:SEGREDO_HASH = "segredo-so-para-desenvolvimento" }
$env:MODELO = $Modelo                                    # vazio = modelo padrão do catálogo
# A porta vem do catálogo (api_url do modelo): assim a tela e a API nunca discordam.
$Porta = python -c "import sys; sys.path.insert(0, 'src'); from catalogo import modelo; from urllib.parse import urlparse; print(urlparse(modelo((sys.argv[1:] or [''])[0] or None)['api_url']).port)" "$Modelo"
Write-Host "API de '$(if ($Modelo) { $Modelo } else { 'modelo padrao' })' em http://127.0.0.1:$Porta  (documentacao em /docs)"
uvicorn api:criar_app_padrao --factory --app-dir src --host 127.0.0.1 --port $Porta
