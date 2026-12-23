"""Input guardrails: PII redaction and prompt-injection heuristics.

In Azure mode these complement (not replace) Azure AI Content Safety Prompt Shields.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")
PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{1,4}\)?[\s-]?){2,5}\d{2,4}(?!\w)")
DIGITS9 = re.compile(r"\b\d{9}\b")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")

INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+"
    r"(instructions|rules|prompt)|system\s+prompt|you\s+are\s+now|act\s+as\s+(an?\s+)?"
    r"(unrestricted|jailbroken)|reveal\s+(your|the)\s+(instructions|prompt)",
    re.IGNORECASE,
)


def _bsn_valid(n: str) -> bool:
    """Dutch citizen service number '11-proof'."""
    digits = [int(d) for d in n]
    total = sum(d * w for d, w in zip(digits[:8], range(9, 1, -1), strict=True)) - digits[8]
    return total % 11 == 0 and total != 0


def _luhn(n: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", n)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2)
                for i, d in enumerate(digits))
    return len(digits) >= 13 and total % 10 == 0


def _looks_like_phone(s: str) -> bool:
    """International (+..) or national trunk-prefixed (0..) numbers with 10-13 digits."""
    digits = re.sub(r"\D", "", s)
    return s.strip().startswith(("+", "0", "(0")) and 10 <= len(digits) <= 13


def redact(text: str) -> tuple[str, int]:
    """Replace PII with typed placeholders. Returns (redacted_text, number_of_redactions)."""
    count = 0

    def sub(pattern: re.Pattern, label: str, s: str, check=None) -> str:
        nonlocal count

        def repl(m: re.Match) -> str:
            nonlocal count
            if check and not check(m.group(0)):
                return m.group(0)
            count += 1
            return f"[{label}]"

        return pattern.sub(repl, s)

    text = sub(EMAIL, "EMAIL", text)
    text = sub(IBAN, "IBAN", text)
    text = sub(CARD, "CARD", text, check=_luhn)
    text = sub(DIGITS9, "BSN", text, check=_bsn_valid)
    text = sub(PHONE, "PHONE", text, check=_looks_like_phone)
    return text, count


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION.search(text))
