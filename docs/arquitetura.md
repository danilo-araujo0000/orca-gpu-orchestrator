# Arquitetura

```mermaid
flowchart LR
    OpenCode["Orca IDE / OpenCode"] -->|"Bearer local"| Gateway["Gateway em 127.0.0.1"]
    Gateway -->|"Kernel Jupyter autenticado"| VM["Runtime gerenciado do Colab"]
    VM -->|"Loopback dentro da VM"| Ollama["Ollama / Qwen"]
    VM <-->|"Transferência pelo Jupyter"| Cache["Cache local privado"]
    Cache <-.->|"Sincronização externa"| Drive["Google Drive"]
```

## Da CLI ao runtime

1. `start` calcula o prazo, verifica elegibilidade e cria o runtime pela API oficial, com um identificador de solicitação. `--dry-run` faz apenas o cálculo local e imprime o plano.
2. O supervisor registra a operação em estado local e acompanha a criação. Quando o Colab atribui a VM, ele abre o kernel autenticado do Jupyter. O bootstrap valida a GPU física com `nvidia-smi` e instala uma versão fixada do Ollama, conferindo o SHA-256 do pacote.
3. O supervisor tenta restaurar os objetos do modelo. O kernel verifica o manifesto fixado e aquece o modelo. A fase `ready` depende de o Ollama confirmar suporte a ferramentas e carga integral do modelo na VRAM, com tolerância de até 1% no relato de tamanho. Em uma sessão sem cache, o supervisor publica o cache antes de anunciar `ready`.
4. `launch` abre o OpenCode, com o diretório do terminal como worktree por padrão. O gateway encaminha cada pedido ao kernel, que chama o Ollama em loopback dentro da VM. Para o cliente que solicita SSE, o gateway converte a resposta final em eventos, preservando as chamadas de ferramenta. O texto aparece depois que o Ollama termina a resposta.
5. `stop` solicita o encerramento do supervisor. O supervisor também tenta liberar o runtime quando a sessão fica ociosa, atinge o prazo ou falha. O kernel recebe um temporizador auxiliar durante o bootstrap. [API de runtimes](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create) · [Conexão Jupyter](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes#ConnectionInfo)

O gateway verifica o cabeçalho `Host` e o token. Escuta só em `127.0.0.1` e recusa um segundo pedido de inferência simultâneo com HTTP 429. O lock de estado impede dois supervisores no mesmo diretório. Os arquivos de controle e recuperação pertencem a esse diretório e devem ficar fora do Git. [Implementação do gateway](../orca_gpu/gateway.py) · [Supervisor](../orca_gpu/supervisor.py)

## Perfis de modelo e GPU

| Hardware selecionado | Modelo candidato | VRAM livre mínima | Contexto |
| --- | --- | ---: | ---: |
| A100 | Qwen3-Coder 30B A3B Q4_K_M | 28.000 MiB | 16.384 tokens |
| L4 | Qwen3-Coder 30B A3B Q4_K_M | 20.500 MiB | 8.192 tokens |
| T4 | Qwen3.5 4B | 10.500 MiB | 8.192 tokens |
| T4 com `--model qwen3.5:9b-q4_K_M` | Qwen3.5 9B Q4_K_M | 10.500 MiB | 8.192 tokens |

A T4 usa o runner CUDA 12 do pacote do Ollama. O Qwen3.5 4B ocupa aproximadamente 3,3 GB em disco, o 9B cerca de 6,6 GB e o Qwen3-Coder 30B cerca de 19 GB. Considere espaço temporário para as transferências e diferença entre o tamanho dos arquivos e a memória ocupada pelo modelo em execução. [Perfis no código](../orca_gpu/remote.py) · [Qwen3-Coder](https://ollama.com/library/qwen3-coder/tags) · [Qwen3.5 9B](https://ollama.com/library/qwen3.5%3A9b-q4_K_M)

## Cache e sincronização

O formato `orca-gpu-cache-v1` mantém blobs por SHA-256 e um índice por modelo. A CLI grava objetos em arquivos temporários e checa tamanho e hash antes de disponibilizá-los. O índice só é publicado depois dos objetos. Durante a restauração, os blobs são transferidos em partes pelo Jupyter autenticado, e o manifesto é restaurado por último. O formato da pasta permite reaproveitar a cópia local baixada do Drive. [Implementação do cache](../orca_gpu/cache.py)

Quando os pesos são novos, eles descem do runtime para a pasta escolhida e o Drive para computador sincroniza a cópia depois. Aguarde a sincronização antes de reutilizar o cache em outro host. Use uma pasta privada por conta e host. O notebook interativo usa um cache separado, montado diretamente no Colab. [Alternativa pelo navegador](execucao.md#alternativa-pelo-navegador)

## Orçamento e encerramento

O cálculo usa o menor valor entre o teto informado e o saldo restante após a reserva de **10 CCUs**. Divide esse valor pela taxa em CCUs por hora, limita o resultado a **4 horas** e subtrai **2 minutos** de margem. A CLI recusa valores que deixem menos de um minuto útil. O tempo começa antes do provisionamento e inclui a instalação, a restauração ou a gravação do cache.

Depois de `ready`, o supervisor também encerra após **5 minutos sem inferência**. Um pedido em processamento não conta como inatividade, mas o limite de tempo continua valendo. A CLI solicita uma configuração específica de GPU, sem troca automática. O orçamento é estimado a partir dos números informados, e uma falha de rede pode atrasar a confirmação do encerramento. [Cálculo no supervisor](../orca_gpu/supervisor.py) · [Como recuperar uma sessão](faq.md)
