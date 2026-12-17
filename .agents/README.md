# ThetaForge Codex roles

Use the role's `developer_instructions` when delegating a matching task during a ThetaForge session.

| Role | Assignment | Completion |
| --- | --- | --- |
| `theta_researcher` | Check the upstream API or design a controlled comparison | Protocol or findings with source links and unresolved assumptions |
| `theta_implementer` | Build a scoped benchmark or evolution change | Changed paths, verification commands and results |
| `theta_reviewer` | Review a patch or benchmark report | Findings with evidence, reproducible checks and gaps |

To register the roles by name in Codex, place the TOML files under the project’s `.codex/agents/` directory in a workspace that allows writing to that path.
