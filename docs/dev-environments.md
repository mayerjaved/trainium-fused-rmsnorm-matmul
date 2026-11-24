# Where each piece runs

The Neuron SDK (`nki`, `neuronx-cc`, `torch-neuronx`) only ships **Linux x86_64**
wheels. A Mac can't run the simulator natively, but a Windows PC can, through WSL2.

| Machine | Role | What runs there |
|---|---|---|
| Mac (Apple Silicon) | Editing, math, plots | `pytest tests/test_reference.py tests/test_roofline.py`, `python -m rmsnorm_matmul.roofline`, `scripts/plot_roofline.py` |
| Titan RTX desktop, WSL2 | **Main simulator box, Days 1-3 and 5** | `scripts/setup_neuron.sh`, the simulator tests, trial compiles |
| 3060M laptop, WSL2 | Backup simulator box | Same as the desktop |
| GitHub Codespace | Fallback with no setup | `.devcontainer/` runs the setup script for you |
| Trainium instance | Days 4-6 only, by the hour | Benchmarks and profiles. See `hardware-runbook.md` |

The GPUs aren't used for the Trainium work. See "Optional GPU stretch" in `PLAN.md`.

## Mac

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
pytest                       # kernel tests skip: no nki on macOS
python -m rmsnorm_matmul.roofline --target trn1
```

## WSL2 on a Windows PC

1. In an **admin PowerShell**, run `wsl --install -d Ubuntu-24.04`, reboot, then create your Linux user.
2. In Ubuntu, install the tools:
   ```bash
   sudo apt update && sudo apt install -y git python3.12-venv build-essential
   ```
3. Clone into the **Linux filesystem**, for example `~/code`, and not under `/mnt/c/...`.
   File access across the Windows boundary is many times slower, and compiles feel it.
   ```bash
   mkdir -p ~/code && cd ~/code
   git clone https://github.com/<you>/trainium-fused-rmsnorm-matmul.git
   cd trainium-fused-rmsnorm-matmul
   ```
   For a private repo, install the GitHub CLI (`sudo apt install gh`) and run `gh auth login` first.
4. Install the SDK and check the simulator:
   ```bash
   bash scripts/setup_neuron.sh
   source .venv/bin/activate
   python scripts/smoke_simulator.py
   pytest -v
   ```
5. Editor: install VS Code's **WSL** extension on Windows, then run `code .` from the Ubuntu shell.

WSL2 gets half of the PC's RAM by default. If compiles get killed, raise it in
`%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=24GB
```

## Codespaces

Go to the repo on GitHub, then **Code > Codespaces > Create codespace on main**. The
devcontainer installs the SDK on first boot, which takes a few minutes. The free
monthly quota for personal accounts is enough for this project. Stop the codespace
when you're done.
