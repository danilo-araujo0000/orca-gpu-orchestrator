# orca-gpu-orchestrator

O orca-gpu-orchestrator conecta o **OpenCode** a um modelo **Qwen** executado no **Google Colab**. Você continua trabalhando no terminal e no worktree do **Orca IDE**. O projeto cuida de solicitar a GPU, iniciar o Ollama e liberar a sessão ao terminar.

O OpenCode se comunica com um gateway autenticado no próprio computador. O gateway chega ao runtime pela interface oficial do Colab, sem abrir uma API pública no notebook. O cache dos pesos pode ser reaproveitado entre sessões por uma pasta sincronizada com o Google Drive.

## O que o projeto faz

- Planeja, inicia, inspeciona e encerra sessões pela CLI `orca-gpu` ou pelo alias `debrew`.
- Valida a GPU que o Colab realmente atribuiu e seleciona um perfil de modelo compatível.
- Reutiliza a sessão pronta a partir de diferentes terminais e encerra por inatividade ou prazo de orçamento.
- Oferece uma demonstração offline e notebooks para uso manual pelo navegador.

## Primeiro teste, sem Colab

Com Python 3.11 ou superior, rode na raiz do repositório:

```sh
python -m examples.demo
```

A demonstração não precisa de conta Google, GPU nem CCUs. No JSON de saída, confira:

| Campo | Valor esperado | O que confirma |
| --- | --- | --- |
| `plan.provisioned` | `false` | Nenhuma máquina foi solicitada ao Colab. |
| `gateway.status` | `ready` | O gateway simulado iniciou localmente. |
| `gateway.without_token` | `401` | O gateway exige autenticação. |
| `gateway.final_status` | `stopped` | A sessão de teste foi encerrada. |

Esse teste usa uma resposta simulada: ele não valida credenciais do Google, disponibilidade de GPU nem inferência real. Para uma sessão real, siga o [guia de execução](docs/execucao.md).

## Documentação

| Para | Leia |
| --- | --- |
| Instalar, autenticar no Google e executar a primeira sessão | [Guia de execução](docs/execucao.md) |
| Configurar os atalhos do Orca e abrir o OpenCode no worktree | [Integração com Orca e OpenCode](docs/orca-opencode.md) |
| Entender o fluxo, o gateway, o orçamento e o cache | [Arquitetura](docs/arquitetura.md) |
| Resolver erros de GPU, autenticação, cache e encerramento | [Dúvidas e diagnóstico](docs/faq.md) |
| Conferir o que funcionou e reproduzir os testes | [Validação](docs/validacao.md) |

O fluxo real foi validado em uma Tesla T4 com Qwen3.5 4B. A disponibilidade de hardware depende do Colab. [Resultados e limites da validação](docs/validacao.md)
