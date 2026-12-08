# Guia de execução

Este guia vai da demonstração offline até uma sessão real com o Colab. O uso no worktree e os atalhos ficam no [guia do Orca e OpenCode](orca-opencode.md).

## Pré-requisitos

- Python 3.11 ou superior.
- Para a execução real, o binário OpenCode v2 no computador em que o terminal do Orca roda. Use `debrew launch --opencode CAMINHO` se ele estiver fora do `PATH`.
- Uma conta com acesso à API do Colab, um projeto Google Cloud com `colaboratory.googleapis.com` habilitada, e uma pasta privada acessível para o cache. Os passos a seguir configuram essas partes.

## Experimentar sem conectar ao Google

Clone o repositório e rode a demonstração na raiz:

```sh
git clone https://github.com/danilo-araujo0000/orca-gpu-orchestrator.git
cd orca-gpu-orchestrator
python -m examples.demo
```

O resultado JSON inclui `provisioned: false`, status `ready` do gateway simulado, `without_token: 401` e `final_status: stopped`. A demo usa orçamento fictício, gera a configuração do provedor em dry-run e usa um diretório de estado temporário. Para conferir somente o plano de uma T4:

```sh
python -m orca_gpu start --gpu T4 --dry-run
```

## Instalar a CLI

Crie um ambiente virtual e instale o pacote a partir do repositório.

**Windows com PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[colab]"
.\.venv\Scripts\debrew.exe start --gpu T4 --dry-run
```

Use `.\.venv\Scripts\debrew.exe` nos exemplos seguintes ou ative o ambiente para obter `debrew` no `PATH`.

**Linux ou macOS**

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ".[colab]"
debrew start --gpu T4 --dry-run
```

No macOS com Homebrew, também é possível usar `brew install pipx`, `pipx ensurepath` e, em um novo terminal na raiz do repositório, `pipx install ".[colab]"`. O pacote instala os comandos `debrew` e `orca-gpu`, que executam a mesma CLI. [Instalação do pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html)

## Conectar a conta do Colab

1. Habilite `colaboratory.googleapis.com` no seu projeto Google Cloud. Crie um cliente OAuth do tipo **App para computador** e guarde o JSON fora do repositório.
2. Autorize a mesma conta que tem acesso ao Colab. O comando abaixo substitui as credenciais ADC no diretório ativo. Para preservar uma credencial já usada em outro projeto, defina `CLOUDSDK_CONFIG` apontando para um diretório dedicado antes do login e use o mesmo valor no terminal que executa a CLI. Se o ambiente já define `GOOGLE_APPLICATION_CREDENTIALS`, verifique se ele aponta para a credencial correta ou remova essa variável da sessão para usar o arquivo ADC padrão.
3. Configure o projeto de cota e teste a elegibilidade da GPU. O projeto de cota requer a permissão `serviceusage.services.use`.

```sh
gcloud auth application-default login --client-id-file="../oauth-client.json" --scopes="openid,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory"
gcloud auth application-default set-quota-project meu-projeto-gcp
debrew status --check-colab --gpu T4 --shape STANDARD
```

O resultado informa a assinatura e o campo `eligible`. A alocação confirma disponibilidade, e o saldo e a taxa são consultados no painel do Colab. A CLI usa as credenciais ADC separadamente da sessão no navegador. [Login ADC](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/login) · [Projeto de cota](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/set-quota-project) · [Elegibilidade de runtimes](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list)

## Preparar o cache e o orçamento

Aponte `--drive-cache` ou `ORCA_GPU_DRIVE` para a **pasta existente que conterá** `orca-gpu-cache-v1`. Em um computador com Drive para computador, use uma pasta privada sincronizada. Se você já tem uma cópia do cache no Drive e usa um host sem o cliente de sincronização, baixe a pasta inteira e passe o caminho da pasta pai. A CLI grava no sistema de arquivos local. O cliente do Drive se encarrega da sincronização. [Drive para computador](https://support.google.com/drive/answer/10838124)

No painel autenticado, confirme o saldo em CCUs e a taxa horária da GPU e configuração escolhidas. Em hosts compatíveis, a CLI oficial do Colab também oferece `colab usage` para consultar saldo e taxa observada, quando disponível. Informe o teto que você aceita gastar. As variáveis abaixo devem conter **seus valores verificados**. Use ponto como separador decimal. [CLI oficial do Colab](https://github.com/googlecolab/google-colab-cli) · [Planos e preços](https://colab.research.google.com/signup)

```sh
debrew start --gpu T4 --shape STANDARD --drive-cache "$CACHE_DRIVE" --balance-ccu "$SALDO_CCU" --rate-ccu-hour "$TAXA_CCU_HORA" --approve-ccu "$TETO_CCU" --dry-run
```

Defina `CACHE_DRIVE` como o caminho da pasta privada, `SALDO_CCU` como o saldo disponível, `TAXA_CCU_HORA` como a taxa da GPU e `TETO_CCU` como o máximo que você deseja gastar. O exemplo usa a mesma sintaxe de referência às variáveis em Bash, Zsh e PowerShell. Confira `active_seconds_with_buffer` antes de seguir. O prazo inclui inicialização e cache. O supervisor calcula a duração com a taxa informada e tenta encerrar antes do teto. A cobrança é contabilizada pelo Google. [Como o orçamento funciona](arquitetura.md#orçamento-e-encerramento)

## Iniciar, usar e liberar

1. Rode o mesmo comando sem `--dry-run`. Mantenha o terminal do supervisor aberto.
2. Em outro terminal, rode `debrew status` até a fase `ready`. O primeiro download pode levar vários minutos.
3. Abra o terminal do worktree e rode `debrew launch`. Para um teste de texto, use `debrew launch --prompt "Responda apenas com COLAB_OK"`.
4. Ao terminar, rode `debrew stop` e depois `debrew status`. Em caso de falha, confira as sessões no painel do Colab e siga o [guia de diagnóstico](faq.md).

Para pedir o Qwen3.5 9B, acrescente `--model qwen3.5:9b-q4_K_M` ao comando da T4. A validação ao vivo desse perfil está pendente. Confira os [perfis de modelo e GPU](arquitetura.md#perfis-de-modelo-e-gpu).

## Alternativa pelo navegador

Importe [Colab-T4.ipynb](../Colab-T4.ipynb) ou [Colab-A100.ipynb](../Colab-A100.ipynb) no Google Colab. Escolha a GPU e confira o orçamento antes de conectar. Execute as células uma a uma. A primeira célula de código verifica a GPU real antes de montar o Drive ou baixar pesos e encerra a sessão se o hardware for diferente. A última célula desconecta o runtime. O notebook usa `MyDrive/orca-gpu-notebook` após o consentimento do Drive, e os prompts são digitados no próprio notebook. [Encerramento programático de runtimes](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py)

Para gerar as outras variantes:

```sh
debrew start --gpu L4 --interactive Colab-L4.ipynb
debrew start --gpu T4 --model qwen3.5:9b-q4_K_M --interactive Colab-T4-9B.ipynb
```

A geração grava um notebook local e deixa o provisionamento para a conexão manual no Colab.
