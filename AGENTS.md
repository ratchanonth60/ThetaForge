# ThetaForge

ThetaForge tests whether Theta-200M's latent space improves search over neural network weights. Start with the CIFAR-10 CNN and the benchmark protocol in [README.md](README.md).

- **Memory.** Read [MEMORY.md](MEMORY.md) at session start. Update it when verified results, decisions, or blockers change. Link the run report and record its command, seed, checkpoint revision and budget for new benchmark results.
- **Experiments.** Select candidates on the validation split and report held-out test metrics after selection. Match starting networks and the selected budget across search arms. Use the actual checkpoint for claims about Theta-200M.
- **Verification.** Run `python -m unittest discover -s tests` after benchmark or evolution changes. Run the relevant CIFAR-10 command from the README when the checkpoint and dataset are available. Record the proof level in memory.
- **Delegation.** Use the [Codex role definitions](.agents/README.md) when assigning research, implementation, or review. The coordinating agent owns integration and memory updates.
- **Local tools.** Follow `~/.codex/RTK.md` when available.
