# Installation

This project uses [uv](https://docs.astral.sh/uv/) to manage its Python
environment and dependencies. Install uv first (see the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

1. Sync the environment. This automatically provisions Python 3.12, resolves
   every dependency from the locked versions in `uv.lock`, and installs the
   pinned `timm` build (the PyTorch Image Models commit `b87d98b`) directly from
   git — no separate install step is required.
   ```
   uv sync
   ```

2. Run any command inside the environment with `uv run`, for example:
   ```
   uv run python LoRAX/main_lorax.py --help
   ```

You're ready to go! See the [README](README.md) for the full training and
evaluation commands.
