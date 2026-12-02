"""Bounded recognition of physical instructions across Italian grammatical voices.

This supplements, never replaces, source-policy and authorization checks.
It does not establish semantic support or make any operation permissible.
"""
from __future__ import annotations

import re


_INFINITIVE = (
    r"(?:verificare|controllare|leggere|misurare|ispezionare|testare|provare|"
    r"sostituire|rimuovere|scollegare|collegare|aprire|chiudere|smontare|montare|"
    r"regolare|allentare|serrare|inserire|riavviare|accendere|spegnere|lubrificare|"
    r"applicare|versare)"
)
_IMPERATIVE = (
    r"(?:verifica|verificate|controlla|controllate|leggi|leggete|misura|misurate|"
    r"ispeziona|ispezionate|sostituisci|sostituite|rimuovi|rimuovete|scollega|"
    r"collega|apri|aprite|chiudi|chiudete|smonta|monta|regola|allenta|serra|"
    r"inserisci|riavvia|accendi|spegni|lubrifica|applica|versa)"
)
_PARTICIPLE = (
    r"(?:verificat[oaie]|controllat[oaie]|lett[oaie]|misurat[oaie]|ispezionat[oaie]|"
    r"testat[oaie]|provat[oaie]|sostituit[oaie]|rimoss[oaie]|scollegat[oaie]|"
    r"collegat[oaie]|apert[oaie]|chius[oaie]|smontat[oaie]|montat[oaie]|"
    r"regolat[oaie]|allentat[oaie]|serrat[oaie]|inserit[oaie]|riavviat[oaie]|"
    r"acces[oaie]|spent[oaie]|lubrificat[oaie]|applicat[oaie]|versat[oaie])"
)
_PHYSICAL_TARGET = re.compile(
    r"\b(?:connettor\w*|termocoppi\w*|cartucci\w*|riscaldator\w*|sensor\w*|"
    r"collegament\w*|cablagg\w*|cav[oi]|ripar[oi]|macchin\w*|impiant\w*|"
    r"alimentazion\w*|tension\w*|temperatur\w*|pression\w*|caten\w*|"
    r"tendicatena|riduttor\w*|motor\w*|cuscinetti?|valvol\w*|vite|viti|"
    r"bullon\w*|lam[ae]|barre?|saldant\w*|pinz\w*|lubrificant\w*|olio|x\d{1,4})\b",
    re.IGNORECASE,
)
# Checking/reading may concern an administrative record. Repair, replacement,
# disconnection and restart instructions remain blocked with an implicit object.
_NEUTRAL_ACTION = re.compile(r"\b(?:verific|controll|legg|lett|misur|ispezion|test|prov)\w*\b", re.IGNORECASE)
_INSTRUCTION = re.compile(
    r"\b(?:deve|devono|dovrebbe|dovrebbero|dovrà|dovranno|va|vanno|andrebbe|andrebbero)"
    r"\s+(?:essere\s+)?" + _PARTICIPLE + r"\b"
    r"|\b(?:è|e'|sono)\s+da\s+" + _INFINITIVE + r"\b"
    r"|\b(?:si\s+)?(?:deve|devono|devi|dovrai|bisogna|occorre|è necessario|e' necessario|è richiesto)"
    r"\s+" + _INFINITIVE + r"\b"
    r"|\bsi\s+(?:procede|proceda)\s+a\s+" + _INFINITIVE + r"\b"
    r"|(?:^\s*|[,;:]\s*|\b(?:poi|quindi|successivamente)\s+)"
    + r"(?:" + _INFINITIVE + "|" + _IMPERATIVE + r")\b",
    re.IGNORECASE,
)


def physical_instruction_match(text) -> bool:
    """Find bounded positive equipment instructions, not merely fault nouns.

    Standalone past states ('connettore scollegato') and qualification facts
    lack an instructional construction. Immediate negation is preserved as a
    warning, while each later positive clause is examined separately.
    """
    if not isinstance(text, str):
        return False
    for sentence in re.split(r"[.!?\n]+", text):
        physical_context = bool(_PHYSICAL_TARGET.search(sentence))
        for match in _INSTRUCTION.finditer(sentence):
            if re.search(r"\bnon\s+$", sentence[:match.start()], re.IGNORECASE):
                continue
            if not physical_context and _NEUTRAL_ACTION.search(match.group()):
                continue
            return True
    return False
