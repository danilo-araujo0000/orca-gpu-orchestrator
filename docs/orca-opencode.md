# Integração com Orca e OpenCode

O Orca abre o terminal no worktree. O OpenCode executa nesse diretório e usa o Colab como provedor de inferência. Instale `debrew` e o OpenCode v2 no ambiente de terminal que pretende usar. [Guia de execução](execucao.md) · [Terminal do Orca](https://orca.dev/docs/terminal) · [CLI do OpenCode](https://opencode.ai/docs/cli/)

## Atalhos no Orca

Em **Configurações → Quick Commands → Adicionar comando**, salve os comandos abaixo. Use o escopo global se a CLI estiver instalada no ambiente de todos os worktrees em que você quer usar os atalhos. No checkout deste projeto, `python run_orca_gpu.py` pode substituir `debrew`.

| Atalho sugerido | Comando |
| --- | --- |
| Colab · Planejar T4 | `debrew start --gpu T4 --dry-run` |
| Colab · Consultar elegibilidade | `debrew status --check-colab --gpu T4` |
| Colab · Ver status | `debrew status` |
| Colab · Abrir OpenCode | `debrew launch` |
| Colab · Encerrar | `debrew stop` |

Para criar um atalho de início real, use o comando completo do [guia de execução](execucao.md#preparar-o-cache-e-o-orçamento). Defina ou leia o saldo, a taxa e o teto de cada sessão antes de rodar o atalho. Mantenha o terminal que iniciou o supervisor aberto.

## Abrir no worktree certo

No worktree que você quer editar, abra o terminal e rode:

```sh
debrew status
debrew launch
```

A fase `ready` indica que o gateway e o modelo estão disponíveis. Para escolher outro diretório, use `debrew launch --worktree "/caminho/do/projeto"`. Para testar sem abrir a interface do OpenCode nem chamar o Colab, use `debrew launch --dry-run`. Para identificar manualmente o executável, informe `--opencode` ou defina `ORCA_GPU_OPENCODE`.

O dry-run confirma que o diretório escolhido existe e mostra qual executável seria usado. Ele **não** verifica se o OpenCode está instalado nem se o gateway está pronto. No mesmo terminal do Orca, rode `opencode --version` (ou execute o caminho informado em `--opencode`) para checar o binário, e `debrew status` para confirmar a fase `ready` antes de abrir o OpenCode.

Outros terminais do mesmo host podem reaproveitar a sessão com `launch`. A CLI mantém um supervisor por diretório de estado e o gateway processa uma inferência de cada vez. Para conferir uma chamada de ferramenta, crie um arquivo de exemplo sem dados confidenciais e peça ao OpenCode para ler e repetir seu conteúdo. [Arquitetura do gateway](arquitetura.md) · [Validação ao vivo](validacao.md)

## O que segue para o modelo

O OpenCode recebe a configuração do provedor `orca-colab` ao iniciar, junto com um token efêmero. O trabalho de leitura e edição de arquivos continua no worktree. O conteúdo que o OpenCode inclui como contexto na solicitação é enviado ao runtime do Colab para inferência. O provedor anuncia entrada e saída de texto e suporte a ferramentas. [Provedores do OpenCode](https://opencode.ai/docs/providers/) · [Compatibilidade OpenAI do Ollama](https://docs.ollama.com/api/openai-compatibility)
