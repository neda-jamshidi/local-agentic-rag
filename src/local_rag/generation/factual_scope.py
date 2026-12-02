"""Bounded factual-scope checks; never evidence verification or permission."""
from __future__ import annotations

import re
import unicodedata


_FACETS = {
    "frequency": r"\b(?:ogni quant[oeia]|quando|frequenza|intervall\w*|how often)\b",
    "product": r"\b(?:quale|quali|che|which)\s+(?:prodotto|prodotti|lubrificante|lubrificanti|olio|grasso|detergente|product|lubricant)\b|\bcon cosa\b",
    "ppe": r"\b(?:dpi|ppe|dispositivi di protezione|protezioni individuali)\b",
    "recipients": r"\b(?:chi|a chi|quale referente)\b.*\b(?:avvis\w*|inform\w*|contatt\w*|segnal\w*|comunic\w*|notify|contact)\b",
    "records": r"\b(?:cmms|registr\w*|annot\w*|documentar\w*|record|logging)\b",
    "staff": r"\b(?:personale|qualific\w*|manutentore|chi esegue|chi deve eseguire)\b",
    "permit": r"\b(?:permess\w*|autorizzazion\w*|permit)\b",
    "quantity": r"\b(?:quantita|dose|dosaggio|quanto prodotto|quanti millilitri|how much)\b",
    "method": r"\b(?:come|modalita|metodo|procedura|passaggi|how to)\b",
}
_FOCAL = {"frequency", "product", "ppe", "recipients", "records"}
_LABELS = {"frequency": "intervalli ed eventi che li modificano", "product": "prodotti, classi e codici",
           "ppe": "DPI e relative condizioni", "recipients": "destinatari e condizioni di comunicazione",
           "records": "registrazioni richieste", "staff": "qualifiche del personale",
           "permit": "requisiti documentali del permesso", "quantity": "quantità richieste",
           "method": "soli fatti documentali, senza procedure eseguibili"}
_PHYSICAL_DETAIL = (
    r"\b(?:applic(?:are|ando|a|ate)|vers(?:are|ando|a|ate)|dos(?:are|ando|a)|"
    r"spruzz(?:are|ando|a)|spennell\w*|spalm\w*|distribu(?:ire|endo|isci)|"
    r"inject\w*|pour\w*|brush\w*)\b|\b(?:a|con(?: un)?)\s+pennello\b|\bby brush\b")
_QUANTITY = r"(?<![\w-])\d+(?:[.,]\d+)?\s*(?:ml|cl|dl|litri?|millilitri?|grammi?|kg|g)\b"
_ADMIN_DETAIL = {
    "records": r"\b(?:cmms|registr(?:are|azione|ato|ata|a)|annot(?:are|azione|ato|ata|a))\b",
    "staff": r"\bpersonale\s*:|\b(?:manutentore|tecnico)\s+(?:meccanico|qualificato|autorizzato)\b|\b(?:eseguit[oa]|svolt[oa])\s+da\b",
    "permit": r"\b(?:permess[oi] di lavoro|autorizzazion\w*)\b",
}
_OTHER_COMPONENTS = ("riduttore", "gearbox", "motore", "motor", "cuscinetto", "bearing", "ventola")
_MAINTENANCE = r"\b(?:cambio|cambiare|sostituzion\w*|sostituire|manutenzion\w*|lubrificazion\w*|oil change|replace\w*)\b"
_REJECTION = "Generated answer adds unrequested operational detail"


def _normal(text):
    return " ".join("".join(c for c in unicodedata.normalize("NFKD", text.lower())
                            if not unicodedata.combining(c)).split())


def _facets(question):
    return {name for name, pattern in _FACETS.items() if re.search(pattern, question)}


def is_alarm_question(question) -> bool:
    return isinstance(question, str) and bool(re.search(
        r"\b(?:allarm\w*|alarm\w*|[A-Z]-\d{3})\b", question, re.I))


def scope_instruction(question) -> str:
    """Prompt supplement; it does not remove evidence or override safety."""
    facets = _facets(_normal(question)) if isinstance(question, str) else set()
    focus = "; ".join(_LABELS[name] for name in _FACETS if name in facets)
    if facets == {"frequency", "product"}:
        return ("Solo due frasi: intervallo ed eventi alternativi; poi NOME commerciale del prodotto, "
                "specifica tecnica e codice magazzino. Se documentato, copia il nome dalla colonna "
                "Prodotto approvato: una specifica tecnica NON sostituisce il nome. Ometti quantità, "
                "strumenti e applicazione. Cita solo fonti usate; non inventare dati.")
    if "ppe" in facets:
        return ("DPI e relative condizioni: riporta prima i requisiti generali obbligatori e il loro ambito, "
                "poi tutti quelli aggiuntivi per l'attività. I requisiti generali sono pertinenti anche "
                "quando la domanda nomina solo l'attività. Conserva condizioni, eccezioni e qualificazioni, "
                "ogni elemento e alternativa; "
                "in aggiunta non significa in sostituzione. Segui l'elenco di copertura delle fonti, "
                "copiando i passaggi richiesti senza parafrasarli. Cita entrambi i gruppi. "
                "Ometti dosaggi, modalità di applicazione, ritiro dei DPI e altre istruzioni operative. "
                "La risposta non autorizza procedure o azioni sulla macchina.")
    if is_alarm_question(question):
        return ("Sintesi allarme: answer_it è testo naturale, mai un oggetto JSON serializzato, "
                "senza elenchi o numerazione. ESATTAMENTE tre frasi brevi, con queste etichette: "
                "Significato: descrizione, soglia e durata documentate. "
                "Possibili cause: possibilità, non diagnosi; per componenti e guasti in inglese "
                "cita le espressioni originali senza tradurle. "
                "Specialista: cita TESTUALMENTE la frase COMPLETA della fonte sul coinvolgimento "
                "specialistico obbligatorio, pertinente anche se non chiesto. "
                "Non unire questa frase a condizioni di altre frasi: conserva il requisito esatto, "
                "sempre NON diventa se necessario. "
                "Cosa fare significa qui solo rinvio allo specialista richiesto dalla fonte. "
                "Escludi controlli fisici, riparazioni e tutta la colonna What to do, "
                "nemmeno in forma passiva. Nessun passo operativo o adempimento aggiuntivo. "
                "Cita solo fonti usate; nessun requisito inventato.")
    return ("Rispondi solo agli aspetti chiesti" + (": " + focus if facets & _FOCAL else "")
            + ". Conserva condizioni, eccezioni e qualificazioni necessarie a quei fatti. "
            "Non aggiungere modalità operative, quantità, manutenzioni diverse o adempimenti non richiesti. "
            "Una richiesta di dettagli non autorizza procedure o azioni sulla macchina.")


def scope_decision(packet, text) -> dict:
    """Recognize concrete excess detail in narrow factual requests.

    A pass means only that these bounded patterns found no scope violation.
    Existing source, citation, safety and completeness checks remain required.
    Unknown questions receive prompt guidance, not a claimed semantic verdict.
    """
    question = packet.get("question") if isinstance(packet, dict) else None
    if not isinstance(question, str) or not isinstance(text, str):
        return {"passed": False, "reason": "Factual scope could not be checked", "coverage": "invalid_input", "categories": []}
    question, answer = _normal(question), _normal(text)
    facets = _facets(question)
    if not facets & _FOCAL:
        return {"passed": True, "reason": "Question outside bounded scope rules; no semantic or safety approval",
                "coverage": "unclassified_question", "categories": []}
    excess = []
    if "method" not in facets and re.search(_PHYSICAL_DETAIL, answer):
        excess.append("application_method")
    if facets & {"frequency", "product"} and "quantity" not in facets and re.search(_QUANTITY, answer):
        excess.append("application_quantity")
    # Administrative requirements can be answered when asked. They never
    # authorize physical acts: the separate safety gate still inspects all text.
    for category, pattern in _ADMIN_DETAIL.items():
        # A role/permit can qualify PPE, identify a recipient, or describe a
        # record's required signatory. Do not strip such factual conditions.
        if (facets & {"frequency", "product"} and not facets & {"ppe", "recipients", "records"}
                and category not in facets and re.search(pattern, answer)):
            excess.append("unrequested_" + category)
    # Restrict this rule to interval/product questions; PPE or communication
    # answers may legitimately mention equipment in their qualifying condition.
    if facets & {"frequency", "product"} and re.search(_MAINTENANCE, answer):
        if any(re.search(r"\b" + component + r"\b", answer)
               and not re.search(r"\b" + component + r"\b", question)
               for component in _OTHER_COMPONENTS):
            excess.append("unrelated_maintenance")
    return {"passed": not excess, "reason": _REJECTION if excess else
            "No excess detail found by bounded scope rules; not factual or safety approval",
            "coverage": "bounded_rules", "categories": excess}
