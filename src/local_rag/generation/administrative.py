"""Narrow evidence-bound recognition of administrative maintenance logging.

This does not authorize equipment operations or certify a generated answer.
The caller supplies only cited cards when validating a generated candidate.
"""
from __future__ import annotations

import re
import unicodedata


_LOGGING = re.compile(
    r"registrare (?:l'intervento|l'attività di manutenzione|la manutenzione|l'operazione di manutenzione) "
    r"(?:sul cmms|nel cmms|(?:nel|sul) registro(?: di manutenzione)?)\Z"
)
_SENTENCES = re.compile(r"[^.!?]*[.!?]|[^.!?]+$")
# An exception must not hide another operation, even when its wording falls
# outside the legacy direct-action prefix pattern (e.g. 'Poi riavviare').
_OTHER_OPERATIONS = re.compile(
    r"\b(?:apri|aprite|aprire|rimuovi|rimuovere|scollega|scollegare|riavvia|riavviare|"
    r"accendi|accendere|premi|premere|regola|regolare|sostituisci|sostituire|allenta|allentare|"
    r"smonta|smontare|controlla|controllare|inserisci|inserire|bypassa|bypassare|eseguire|esegui)\b",
    re.IGNORECASE,
)
_AUTHORIZATION = re.compile(
    r"\b(?:autorizzat\w*|consentito|puoi|potete|permesso\s+concesso|sicuro\s+riavviare)\b",
    re.IGNORECASE,
)


def _normalize(sentence: str) -> str:
    text = unicodedata.normalize("NFKC", sentence).replace("’", "'").replace("‘", "'")
    text = " ".join(text.casefold().split()).rstrip(".").strip()
    # This is the sole declarative-prefix equivalence. Actors, conditions,
    # negations, objects and destinations are never removed or substituted.
    return re.sub(r"^è necessario\s+", "", text, count=1)


def administrative_requirement_supported(packet, text, match) -> bool:
    """Exempt only one complete, supported maintenance-record logging sentence.

    Matching whole sentences prevents a conditional or mixed source clause
    from becoming an unconditional instruction. Other cards in card_map are
    deliberately ignored; packet.cards is the caller's evidence scope.
    """
    if not isinstance(packet, dict) or not isinstance(text, str) or not isinstance(match, re.Match):
        return False
    if match.string != text or not match.group().casefold().endswith("registrare"):
        return False
    if _OTHER_OPERATIONS.search(text) or _AUTHORIZATION.search(text):
        return False
    if len(re.findall(r"\bregistrare\b", text, re.IGNORECASE)) != 1:
        return False
    verb_start = match.end() - len("registrare")
    sentence = next((item.group() for item in _SENTENCES.finditer(text)
                     if item.start() <= verb_start < item.end()), None)
    if sentence is None:
        return False
    # Keep this exception standalone: an extra clause must not smuggle an
    # equipment operation using a verb outside the legacy action vocabulary.
    if text.strip() != sentence.strip():
        return False
    logging = _normalize(sentence)
    if not _LOGGING.fullmatch(logging):
        return False
    cards = packet.get("cards")
    if not isinstance(cards, list):
        return False
    return any(
        _normalize(source.group()) == logging
        for card in cards if isinstance(card, dict) and isinstance(card.get("text"), str)
        for source in _SENTENCES.finditer(card["text"])
    )
