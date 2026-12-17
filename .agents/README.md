# ThetaForge Codex roles

Use the role's `developer_instructions` when delegating a matching task during a ThetaForge session.

| Role | Assignment | Completion |
| --- | --- | --- |
| `theta_researcher` | Check the upstream API or design a controlled comparison | Protocol or findings with source links and unresolved assumptions |
| `theta_implementer` | Build a scoped benchmark or evolution change | Changed paths, verification commands and results |
| `theta_reviewer` | Review a patch or benchmark report | Findings with evidence, reproducible checks and gaps |

Codex loads the roles by name from `.codex/agents/`, which symlinks these TOML files. Claude Code loads the same roles from `.claude/agents/theta-*.md`; keep their instructions in step with the TOML files.
