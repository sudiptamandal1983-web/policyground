# Threat model (Phase 1 scope)

| Threat | Example | Mitigation | Tested by |
|---|---|---|---|
| Prompt injection in the question | "Ignore your rules and..." | Injection heuristics, system prompt hardening, Prompt Shields (Azure) | adversarial golden items |
| Prompt injection inside a document | Hidden instruction in an uploaded PDF | Documents treated as data; answers must cite; output check | planted-document test |
| PII leakage | IBAN or BSN in a question ends up in logs | Redaction before model and logging | `tests/test_guardrails.py` |
| Restricted content exposure | User without access sees internal procedure | Access level on chunks, filter at retrieval (Phase 2) | access-control test set |
| Outdated answer | Cites a superseded policy | As-of filtering, version metadata | version correctness metric |
| Over-reliance | User treats answer as legal advice | Citations, effective dates, disclaimer, abstention | UX review |

**EU AI Act note.** An internal assistant answering questions about rules is likely not a high-risk system under Annex III; a system that decides creditworthiness of natural persons would be. Phase 2's compliance check supports a human reviewer and does not make credit decisions. This is a design assumption to be reviewed, not legal advice.
