# Validação

Os resultados abaixo distinguem os testes locais, a execução automatizada no GitHub e a sessão real no Colab.

| Verificação | Resultado |
| --- | --- |
| Demonstração local | Planejamento com orçamento fictício, gateway em 127.0.0.1, HTTP 401 sem token e resposta simulada com token. Inclui inspeção do provedor do OpenCode e encerramento com estado isolado. |
| Testes automatizados | Cobrem exclusão mútua, concorrência, orçamento, estado de recuperação, cache por SHA-256, notebooks, autenticação e conversão da resposta OpenAI em SSE. |
| GitHub Actions | Instalação do pacote, suíte padrão e demo com o alias `debrew` passaram em Windows, Ubuntu e macOS no primeiro envio. |
| Tesla T4 Standard com Qwen3.5 4B | Validado em um runtime real. O OpenCode v2 recebeu texto e usou a ferramenta nativa de leitura de arquivo. O modelo carregou na GPU e o supervisor encerrou a sessão após cinco minutos de inatividade. |
| Google Drive | Tamanho e SHA-256 dos objetos conferidos em pasta privada. Uma segunda sessão restaurou a cópia local sincronizada com os mesmos hashes. |
| Qwen3.5 9B na T4 | O perfil e o manifesto foram conferidos. A execução desse modelo na GPU segue pendente. |
| A100 e L4 | Os perfis são configuráveis. A inferência nessas duas GPUs segue sem validação ao vivo. |

[Primeira execução do GitHub Actions](https://github.com/danilo-araujo0000/orca-gpu-orchestrator/actions/runs/48042310999)

## Reproduzir sem Colab

Na raiz do repositório:

```sh
python -m examples.demo
python -m unittest discover -s tests -v
```

A suíte padrão usa sessões simuladas. Para incluir o teste com Jupyter real em CPU, instale `.[colab]`, `jupyter-server` e `ipykernel` e defina `ORCA_TEST_JUPYTER=1`. Para incluir o teste com um binário real do OpenCode e modelo simulado, defina `ORCA_TEST_OPENCODE` com o caminho do executável. Com os dois testes opcionais ativados, a preparação original passou **25 testes locais**.

## Reproduzir em uma GPU

Siga o [guia de execução](execucao.md) para autorizar o orçamento e iniciar uma T4 Standard. Aguarde `ready` e rode `debrew launch --prompt "Responda apenas com COLAB_OK"`. No mesmo runtime, peça que o OpenCode leia um arquivo de exemplo e devolva um marcador que só existe no arquivo. Use `debrew stop` ao terminar e confirme o encerramento em `debrew status`.

O Google diferencia elegibilidade da conta e criação do runtime. Um erro `NO_RUNTIMES` antes da criação indica que a máquina não foi atribuída. [Criação de runtimes](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create) · [Limites do Colab](https://research.google.com/colaboratory/faq.html#resource-limits)
