# ADR 0003: Abstain rather than guess

**Status:** accepted

**Context.** In compliance, a confident wrong answer is worse than no answer.

**Decision.** Two abstention checks: (1) retrieval confidence below a threshold tuned on the golden set by abstention F1; (2) the model must cite retrieved chunks, otherwise the answer is replaced with a refusal. Refusals say what was searched and suggest who to ask.

**Consequences.** Some answerable questions will be refused. Abstention precision and recall are tracked separately so the trade-off is explicit.
