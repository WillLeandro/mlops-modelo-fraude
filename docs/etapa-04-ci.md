# Etapa 4: CI (GitHub Actions)

## O que é
Um robô do GitHub que roda os testes automaticamente a cada push e a cada pull request. Se algum teste falhar, o PR fica vermelho e não deve ser aprovado.

## Arquivos
| Arquivo | Papel |
|---|---|
| `mlops-modelo-cdc/.github/workflows/ci.yml` | Roda `pytest` do repo do modelo (ficha, split fora do tempo, KS, gerador). |
| `mlops-plataforma-cdc/.github/workflows/ci.yml` | Roda `pytest` da plataforma (política; depois API e monitoramento). |

## Por que assim (e alternativas)
- **Dois repos, dois CIs:** cada time é dono do seu, e o do modelo não depende de nada da plataforma.
- **Só testes rápidos no CI:** o gate precisa de MLflow e de um candidato; rodá-lo no CI quebraria sem candidato. Ele roda na promoção.
- **Alternativa:** rodar tudo localmente à mão. Funciona, mas depende de memória humana; o CI torna o teste obrigatório e visível no PR.

## O que acontece se faltar
Uma edição no YAML da política (ou no treino) pode quebrar uma regra e ninguém perceber até a produção.

## Como ver funcionando
Suba o repo no GitHub, crie uma branch, altere algo (ex.: inverta `aprovar_ate` e `analisar_ate`), abra um PR e veja o check ficar vermelho. Volte a alteração e veja ficar verde.

## Em produção
O CI seria exigido como "status check obrigatório" na proteção da branch `main`, mais CODEOWNERS (Políticas aprovam mudanças em `config/`).

## Perguntas de defesa
1. *Por que o gate não roda no CI?* Depende de um modelo candidato e do MLflow; roda na promoção.
2. *Como impeço que alguém dê merge com teste vermelho?* Branch protection com check obrigatório.
3. *Quem aprova mudança de política?* CODEOWNERS apontando para Políticas.
