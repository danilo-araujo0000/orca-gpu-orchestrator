# orca-gpu-orchestrator

Abre o OpenCode v2 no diretório de trabalho do Orca e usa Qwen em um runtime gerenciado do Google Colab. O OpenCode fala com um gateway autenticado em `127.0.0.1`. O gateway usa a API oficial do Colab e um kernel Jupyter autenticado. O Ollama também fica em loopback, dentro da VM.

## Demonstração local

Na raiz do projeto, com Python 3.11 ou superior, rode:

```sh
python -m examples.demo
```

A demo funciona sem credenciais, sem GPU e sem alocar recursos do Google. Ela faz o planejamento de uma T4 com orçamento fictício, verifica o provedor do OpenCode em dry-run e sobe um gateway local que exige token. O gateway recusa uma chamada sem token com HTTP 401, entrega uma resposta simulada à chamada autenticada e aceita o comando de encerramento.

```mermaid
flowchart LR
    Orca["Orca IDE / OpenCode"] -->|"Bearer local"| Gateway["Gateway em 127.0.0.1"]
    Gateway -->|"Jupyter autenticado"| VM["Runtime do Colab"]
    VM -->|"Loopback"| Ollama["Ollama / Qwen"]
    VM <-->|"Pesos verificados"| Cache["Pasta local sincronizada com o Drive"]
```

## Instalação e alias `debrew`

Em um ambiente virtual de Python, instale o projeto da cópia local:

```sh
python -m pip install ".[colab]"
debrew start --gpu T4 --dry-run
debrew status
debrew launch --dry-run
```

`debrew` e `orca-gpu` abrem a mesma CLI. Os dois têm os comandos `start`, `status`, `launch` e `stop`. No macOS com Homebrew, outra opção é instalar o pipx com `brew install pipx`, rodar `pipx ensurepath` e, de um novo terminal na raiz do projeto, executar `pipx install ".[colab]"`. Os comandos também funcionam com `python run_orca_gpu.py` na raiz do repositório. [Instalação do pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html)

Para usar o OpenCode, instale o binário v2 oficial ou informe seu caminho com `launch --opencode`. A integração de texto e ferramentas foi validada na **Tesla T4 Standard** com **Qwen3.5 4B**. [OpenCode](https://opencode.ai/docs/) · [Resultados de validação](VALIDACAO.md)

## Colab e orçamento

1. Habilite `colaboratory.googleapis.com` em um projeto Google Cloud autorizado. Configure as credenciais de usuário do Google (ADC) com a mesma conta do Colab. Se você usa o `gcloud`, crie um cliente OAuth do tipo **App para computador**, guarde o JSON fora deste repositório e autorize o escopo do Colab. O exemplo abaixo usa um projeto e um caminho fictícios. O login atualiza a ADC local. Para isolar uma ADC já usada em outro projeto, use um diretório próprio em `CLOUDSDK_CONFIG` tanto no login quanto no terminal que executa a CLI. [Login ADC](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/login) · [Projeto de cota](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/set-quota-project)

   ```sh
   gcloud auth application-default login --client-id-file="../oauth-client.json" --scopes="openid,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory"
   gcloud auth application-default set-quota-project meu-projeto-gcp
   ```

2. Rode `orca-gpu status --check-colab` para consultar a elegibilidade da A100 Standard sem alocar. Elegibilidade é a permissão informada pela API. A capacidade só é confirmada na hora da alocação. Se a sua conta oferecer A100 apenas com High Memory, faça a consulta separada com `--shape HIGHMEM` e confira a taxa para essa mesma configuração.
3. Confira o saldo atual e a taxa em CCUs/h para a GPU **e** configuração escolhidas. A página oficial autenticada mostra saldo e recarga. Em um host suportado, `colab usage` do Colab CLI oficial mostra saldo e taxa observada, quando disponível. Uma taxa de outra GPU ou de outra configuração não serve para autorizar a A100. A API REST de elegibilidade retorna a assinatura, mas não informa saldo, preço por hora nem cobrança ocorrida.
4. Escolha uma pasta privada do Google Drive para computador e confirme que a sincronização está funcionando. Em Windows, use a pasta montada que aparece no Explorador. Informe essa pasta com `--drive-cache` ou `ORCA_GPU_DRIVE`.
5. Só rode o comando real após obter autorização para o teto de CCUs da sessão. Substitua as três variáveis abaixo pelos valores verificados. Pode acrescentar `--dry-run` para calcular primeiro a duração disponível.

```powershell
debrew start --gpu A100 --shape STANDARD --drive-cache "$cacheDrive" --balance-ccu $saldo --rate-ccu-hour $taxaA100 --approve-ccu $tetoAutorizado
```

Para escolher explicitamente a T4 Standard, use `--gpu T4 --shape STANDARD` e informe a taxa confirmada para a T4. O estado `ready` indica que a GPU, o modelo e o gateway já foram verificados. Para testar a inferência de texto, rode `orca-gpu launch --prompt "Responda apenas: COLAB_OK"`. Para conferir uma chamada de ferramenta, peça ao OpenCode para ler um arquivo sintético no worktree e repetir o seu conteúdo.

A sessão tem um teto de **4 horas**, com **5 minutos sem inferência** após ficar pronta, **reserva de 10 CCUs** e margem de **2 minutos** para tentar encerrar antes do teto. O relógio local do orçamento corre desde a tentativa de provisionamento, incluindo instalação, download e sincronização com o cache. A estimativa usa a taxa informada. O Google mede a cobrança real e a operação pode continuar a consumir se a rede ou o encerramento falharem. Não há compra automática nem troca automática de GPU. A descoberta e a criação usam a API oficial com um identificador exclusivo por tentativa. [API Colab](https://developers.google.com/colab/api/reference/rest) · [Autenticação Google ADC](https://cloud.google.com/docs/authentication/provide-credentials-adc) · [Preços do Colab](https://colab.research.google.com/signup) · [Limites do Colab](https://research.google.com/colaboratory/faq.html)

## Orca e Quick Commands

Mantenha a aba do supervisor aberta. Em outra aba, use `orca-gpu status` até aparecer `ready`. Abra o worktree desejado no Orca e rode `orca-gpu launch` nele, ou indique outro caminho com `--worktree`. Outros terminais podem usar o mesmo runtime. Se já houver um supervisor, `start` recusa criar outro, e o gateway aceita uma inferência por vez. Requisições simultâneas recebem HTTP 429. `orca-gpu stop` encerra apenas o runtime pertencente a esse supervisor e aguarda confirmação.

Crie atalhos em **Configurações → Comandos Rápidos → Adicionar Comando**. Para rodar em worktrees de outros projetos, instale a CLI no host do terminal e selecione o escopo global se fizer sentido. No diretório deste projeto, os mesmos atalhos podem usar `python run_orca_gpu.py`.

| Rótulo | Comando |
| --- | --- |
| Colab · Dry-run T4 | `debrew start --gpu T4 --dry-run` |
| Colab · Consultar T4 | `debrew status --check-colab --gpu T4` |
| Colab · Status | `debrew status` |
| Colab · OpenCode | `debrew launch` |
| Colab · Encerrar | `debrew stop` |

O provisionamento real usa o comando com o orçamento confirmado em cada sessão. O OpenCode recebe a configuração do provedor e um token efêmero por ambiente de processo. O gateway local exige bearer e hostname de loopback, e só oferece listagem de modelo, chat e controles locais. Pedidos de chat seguem para o runtime via Jupyter. O OpenCode mantém o worktree local e envia o conteúdo necessário para inferência. O servidor converte a resposta final em eventos SSE, com chamadas de ferramenta preservadas. A saída aparece após a resposta do Ollama. [Terminal do Orca](https://orca.dev/docs/terminal) · [CLI do Orca](https://orca.dev/docs/cli/overview) · [Provedores do OpenCode](https://opencode.ai/docs/providers/) · [API compatível do Ollama](https://docs.ollama.com/api/openai-compatibility)

## GPU, cache e falhas

| GPU selecionada | Qwen candidato | VRAM livre mínima | Contexto |
| --- | --- | ---: | ---: |
| A100 | Qwen3-Coder 30B A3B Q4_K_M | 28.000 MiB | 16.384 |
| L4 | Qwen3-Coder 30B A3B Q4_K_M | 20.500 MiB | 8.192 |
| T4 | Qwen3.5 4B | 10.500 MiB | 8.192 |

O **Qwen3.5 9B Q4_K_M** está disponível como opção explícita para a T4. Seus arquivos somam aproximadamente 6,6 GB. O perfil exige 10.500 MiB livres e começa com 8.192 tokens de contexto. A validação foi offline. A primeira sessão precisa confirmar o carregamento integral na VRAM e o resultado em uma tarefa real de código. [Qwen3.5 9B Q4_K_M no Ollama](https://ollama.com/library/qwen3.5%3A9b-q4_K_M)

```powershell
orca-gpu start --gpu T4 --model qwen3.5:9b-q4_K_M --dry-run
```

Inclua os parâmetros de orçamento e de cache do começo rápido para iniciar uma sessão autorizada com esse perfil. Para gerar o notebook correspondente, use `orca-gpu start --gpu T4 --model qwen3.5:9b-q4_K_M --interactive Colab-T4-9B.ipynb`.

O bootstrap verifica o hardware real com `nvidia-smi`, instala uma versão fixada do Ollama com SHA-256, valida o manifesto fixado do Qwen, aquece o modelo e verifica no Ollama se o modelo carregou na VRAM. Na T4, o Ollama usa o runner CUDA 12 do próprio pacote. O OpenCode recebe somente capacidades de texto e ferramentas. [Qwen3-Coder no Ollama](https://ollama.com/library/qwen3-coder/tags) · [Qwen3.5 4B no Ollama](https://ollama.com/library/qwen3.5%3A4b) · [Runner do Ollama](https://docs.ollama.com/troubleshooting)

O cache em `orca-gpu-cache-v1` contém objetos por SHA-256 e um índice publicado depois dos pesos. As transferências entre o computador e o Colab passam pelo canal autenticado do Jupyter, em partes. Na primeira execução os pesos descem da VM para a pasta selecionada. Quando essa pasta está sincronizada, o Drive para computador envia a cópia em seguida. A próxima sessão restaura os objetos validados a partir dessa pasta. Em um computador sem o cliente do Drive, é possível baixar a pasta completa `orca-gpu-cache-v1` pelo Drive, preservar a estrutura e informar como `--drive-cache` o diretório que contém a pasta. O Qwen3.5 4B ocupa aproximadamente 3,3 GB e o Qwen3-Coder 30B ocupa cerca de 19 GB. Reserve espaço temporário e aguarde o término da sincronização. Use uma pasta privada por conta e host, com um supervisor de cada vez. [Drive para computador](https://support.google.com/drive/answer/10838124) · [Transferência autenticada do Colab](https://developers.google.com/colab/api/reference/mcp)

Os logs locais ficam em `%LOCALAPPDATA%\orca-gpu-orchestrator\events.log` no Windows e em `$XDG_STATE_HOME/orca-gpu-orchestrator/events.log` ou `~/.local/state/orca-gpu-orchestrator/events.log` no Linux e macOS. O kernel mantém diagnóstico do Ollama em `/content/orca-gpu/ollama.log`. O estado local preserva a referência para recuperação se uma criação ou exclusão ficar sem resposta. Se `status` mostrar `cleanup-needed`, restabeleça a autenticação, rode `stop` e confira a lista de sessões no Colab. Uma criação sem resposta de operação pode exigir confirmação manual de que o runtime deixou de existir antes de mover o arquivo local `runtime.json`. Se o terminal cair, há uma tentativa de desligamento dentro do kernel depois que o bootstrap instala o temporizador. Confira o encerramento no Colab após qualquer falha que deixe esse estado incerto.

## Alternativa pelo navegador

Importe `Colab-A100.ipynb` ou `Colab-T4.ipynb` na interface do Google Colab. Confira orçamento e GPU antes de conectar. Execute as células individualmente. Confira o distintivo de hardware após conectar. Em teste na interface, o próprio Colab atribuiu uma T4 após a seleção de A100 Standard. A primeira célula valida a GPU física e encerra o runtime em caso de divergência, antes de solicitar o orçamento, montar o Drive ou baixar pesos. A última célula também permite desconectar o runtime. O notebook aceita prompts no próprio Colab e grava os pesos em `MyDrive/orca-gpu-notebook` após o consentimento do Drive. Para escolher L4 explicitamente, execute `orca-gpu start --gpu L4 --interactive Colab-L4.ipynb`. [Colab](https://developers.google.com/colab) · [Encerramento programático do notebook](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py)
