# Validação

| Verificação | Resultado |
| --- | --- |
| Demonstração local | Planejamento com orçamento fictício, gateway em 127.0.0.1, HTTP 401 sem token e resposta simulada com token. Inclui inspeção do provedor do OpenCode e encerramento seguro com estado isolado. |
| Testes automatizados | Cobrem exclusão mútua, concorrência, orçamento, estado de recuperação, cache por SHA-256, notebooks, autenticação e conversão da resposta OpenAI em SSE. |
| Tesla T4 Standard e Qwen3.5 4B | Validado em uma sessão real. O OpenCode v2 recebeu resposta de texto e executou a ferramenta nativa de leitura de um arquivo de teste. O modelo carregou na GPU e o supervisor encerrou a sessão após cinco minutos de inatividade. |
| Cache | Objetos confirmados por tamanho e SHA-256 em pasta privada do Drive. Uma segunda sessão restaurou a cópia local sincronizada, com os mesmos hashes. |
| Qwen3.5 9B na T4 | O perfil e o manifesto foram conferidos. A execução do modelo na GPU segue pendente. |
| A100 e L4 | Os perfis são configuráveis. A validação de inferência nessas duas GPUs segue pendente. A disponibilidade depende do Colab no momento do provisionamento. |

## Reprodução

```sh
python -m examples.demo
python -m unittest discover -s tests -v
```

Para incluir o teste com Jupyter real em CPU, instale `.[colab]`, `jupyter-server` e `ipykernel` e defina `ORCA_TEST_JUPYTER=1`. Para testar com o binário real do OpenCode em um ambiente isolado e com modelo simulado, aponte `ORCA_TEST_OPENCODE` para o executável. Para provisionar uma GPU de verdade, siga os passos de autenticação e orçamento do [README](README.md).

O Google documenta a distinção entre a elegibilidade da conta e a criação do runtime. Quando a API responde `NO_RUNTIMES`, uma nova máquina não foi atribuída. [Elegibilidade](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list) · [Criação de runtimes](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create) · [Limites do Colab](https://research.google.com/colaboratory/faq.html#resource-limits)
