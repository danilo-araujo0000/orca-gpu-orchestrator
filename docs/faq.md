# Dúvidas e diagnóstico

## A GPU é elegível, mas recebi `NO_RUNTIMES`

`debrew status --check-colab --gpu T4` consulta elegibilidade sem alocar. O campo `eligible` informa se a conta pode pedir aquele perfil. `NO_RUNTIMES` vem da etapa de atribuição da máquina. Confirme também a configuração de memória, por exemplo `--shape STANDARD` ou `--shape HIGHMEM`. Solicite outro perfil de GPU explicitamente se ele servir ao seu trabalho. O Colab gerenciado decide a região e a capacidade varia com o momento. [Consulta de elegibilidade](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list) · [Regras de disponibilidade](https://research.google.com/colaboratory/faq.html#resource-limits)

## O Colab entregou outra GPU no navegador

Confirme a GPU física com `nvidia-smi`. As células de bootstrap dos notebooks incluídos fazem essa verificação e encerram a sessão se a placa divergir da solicitada. Se você iniciar manualmente outro notebook, use **Ambiente de execução → Desconectar e excluir ambiente de execução** quando terminar. [Notebooks e perfis](execucao.md#alternativa-pelo-navegador)

## Posso usar CPU, TPU ou escolher a região?

Esta CLI oferece perfis de GPU A100, L4 e T4 para rodar o Ollama. O Colab oferece CPU e TPU em fluxos próprios. A TPU exige um motor de inferência compatível. A API do Colab gerenciado permite escolher o acelerador e a configuração de memória, e a região é selecionada pelo Google. [Parâmetros do runtime](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes#RuntimeSpec.Key) · [Inferência em TPU](https://docs.cloud.google.com/tpu/docs/tpu-inference)

## A consulta falhou com autenticação ou permissão

Confirme a conta nas credenciais ADC, o escopo do Colab, a habilitação da API no projeto de cota e a permissão `serviceusage.services.use`. Um `403` merece revisão de permissões e do motivo informado pela API. Se você mudou de conta ou de terminal, confira `CLOUDSDK_CONFIG` e `GOOGLE_APPLICATION_CREDENTIALS`. [Configuração de autenticação](execucao.md#conectar-a-conta-do-colab)

## Por que o `status` não mostra saldo ou taxa?

A consulta de elegibilidade retorna a configuração e a assinatura. A CLI reserva os campos `balance_ccu` e `rate_ccu_hour` como `null` nessa resposta. Confira os valores em **Ver recursos** no Colab ou com `colab usage` onde a CLI oficial for suportada. Informe a taxa da GPU e configuração que vai pedir. [CLI oficial do Colab](https://github.com/googlecolab/google-colab-cli) · [Preparação do orçamento](execucao.md#preparar-o-cache-e-o-orçamento)

## O cache falhou ou a inicialização demora

Confira o caminho passado a `--drive-cache`, o espaço disponível e se a sincronização do Drive terminou. A pasta configurada deve conter `orca-gpu-cache-v1`. O log indica `cache=hit` ou `cache=miss`. Sem cache utilizável, o primeiro download e a cópia dos pesos para o computador fazem parte da inicialização. Se o log apontar um índice ou objeto inválido, confira a cópia privada antes de reutilizá-la. [Formato e fluxo do cache](arquitetura.md#cache-e-sincronização)

## O OpenCode não abre ou não responde

Primeiro rode `debrew status`. Aguarde `ready` e confira o executável com `opencode --version`. Se o executável estiver em outro caminho, passe `--opencode`. Para validar só a configuração, use `debrew launch --dry-run`. HTTP 429 no gateway local indica que outra inferência está em andamento. HTTP 502 indica falha ao encaminhar ou executar o pedido. Consulte o log e teste com um prompt curto no mesmo runtime. [Guia do OpenCode](orca-opencode.md)

## O OpenCode parece parado enquanto espera a resposta

O texto não aparece palavra por palavra. O gateway só envia a resposta ao OpenCode depois que o modelo termina de gerar. Por isso, uma solicitação longa pode ficar um tempo sem mostrar texto mesmo com a sessão funcionando.

Para diferenciar essa espera de uma falha, aguarde a solicitação atual terminar e, se `debrew status` indicar `ready`, rode `debrew launch --prompt "Responda apenas com COLAB_OK"` na mesma sessão. O teste usa o runtime já ativo. Evite enviar outra solicitação enquanto a primeira roda: o gateway atende uma por vez e responde com HTTP 429 às demais.

## A sessão não encerrou ou o status é `cleanup-needed`

1. Restabeleça a autenticação e rode `debrew stop`. A CLI preserva o registro do runtime enquanto o encerramento não puder ser confirmado.
2. Confira a lista de sessões no painel do Colab. Se a sessão do projeto ainda estiver lá, encerre-a pelo Colab.
3. Se o estado local continuar bloqueado mesmo após confirmar que o runtime e a operação de criação já terminaram, preserve uma cópia do registro local antes de tratá-lo como obsoleto.

O estado e o log podem estar em:

| Sistema | Diretório padrão |
| --- | --- |
| Windows | `%LOCALAPPDATA%\orca-gpu-orchestrator` |
| Linux e macOS | `$XDG_STATE_HOME/orca-gpu-orchestrator` ou `~/.local/state/orca-gpu-orchestrator` |

`ORCA_GPU_STATE` altera o diretório de estado. O log local é `events.log` e o runtime mantém `/content/orca-gpu/ollama.log`. Ao relatar um erro, inclua a fase, o horário e a mensagem. Mantenha `control.json`, tokens e arquivos de autenticação fora do relato.
