"""Gera um notebook autônomo para uso manual no Colab."""

import json
from pathlib import Path

from . import remote
from .colab import Failure


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def write_notebook(target, gpu, selected_model=None):
    if target.suffix.lower() != ".ipynb":
        raise Failure("Use a extensão .ipynb para o notebook.")
    _, model, _ = remote.profile_spec(gpu, selected_model)
    overview = f"""# Qwen no Colab

Selecione **{gpu}** no menu do Colab para usar **{model}**. Confira o saldo e a taxa da configuração e autorize o
consumo antes de clicar em **Conectar**. Execute as células individualmente. A primeira
célula de código pede os valores de orçamento para encerrar dentro do teto estimado.

Monte apenas seu Drive privado. O cache contém pesos, sem credenciais. Use uma sessão do
notebook por vez com essa pasta. A inferência fica no notebook. Para usar o OpenCode com
seu worktree local, consulte o caminho REST no README.
"""
    bootstrap = Path(remote.__file__).read_text("utf-8")
    begin = f"""
from decimal import Decimal
from google.colab import drive

try:
    if "_lease" not in globals():
        detect_gpu({gpu!r}, {selected_model!r})
        balance = Decimal(input("Saldo disponível em CCUs: ").strip().replace(",", "."))
        rate = Decimal(input("Taxa confirmada em CCUs/h: ").strip().replace(",", "."))
        approved = Decimal(input("Teto de consumo autorizado em CCUs: ").strip().replace(",", "."))
        if any(not n.is_finite() or not 0 < n <= 1_000_000 for n in (balance, rate, approved)):
            raise ValueError("Valores positivos e finitos são obrigatórios.")
        seconds = min(14400, int(min(approved, balance - 10) * 3600 / rate)) - 120
        if seconds < 60:
            raise ValueError("Orçamento insuficiente com reserva de 10 CCUs e margem de encerramento.")
        arm_guard(seconds)
    drive.mount("/content/drive")
    MODELS = Path("/content/drive/MyDrive/orca-gpu-notebook/models")
    if not MODELS.parent.parent.is_dir():
        raise RuntimeError("Meu Drive não foi montado.")
    result = prepare({gpu!r}, {selected_model!r})
    health = finish()
    mark_ready()
    print(result)
except BaseException:
    disconnect()
    raise
"""
    ask = """prompt = input("Sua pergunta para Qwen: ")
answer = complete({"model": profile["model"], "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 1024, "stream": False}, timeout=100)
print(answer["choices"][0]["message"]["content"])
"""
    notebook = {
        "cells": [cell("markdown", overview), cell("code", bootstrap + "\n" + begin),
                  cell("code", ask), cell("code", "disconnect()\n")],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    try:
        with target.open("x", encoding="utf-8") as out:
            json.dump(notebook, out, ensure_ascii=False, indent=1)
    except FileExistsError:
        raise Failure("O notebook já existe. Escolha outro nome.") from None
