"""Transparent bounded routing; source text and model output never choose tools."""
from __future__ import annotations
import re

PART_CODE = re.compile(r"\b(?!(?:SIM-ASSET|SIM-WO)-)(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]{0,15}(?:-[A-Z0-9]{1,20}){1,3}\b", re.I)
ASSET_ID = re.compile(r"\bSIM-ASSET-[A-Z0-9-]+\b", re.I)
WO_ID = re.compile(r"\bSIM-WO-[A-Z0-9-]+\b", re.I)


def classify(request: dict, context: dict, pending: dict | None = None) -> dict:
    request = dict(request)
    text = request["message"].strip()
    lower = text.casefold()
    explicit = request.get("intent", "auto")
    if pending and explicit == "auto" and request.get("work_order") is None:
        prior = pending.get("request", {})
        # Carry only the explicitly requested lookup, never evidence or approval.
        if pending.get("route") == "inventory" and not re.search(r"\b(come|perché|procedura|crea|apri)\b", lower):
            request.update(intent="inventory", part_query=request.get("part_query") or text)
        elif pending.get("route") == "cmms_lookup" and ASSET_ID.fullmatch(text):
            request.update(intent="cmms_lookup", asset_id=text.upper())
        explicit = request.get("intent", "auto")
    if request.get("work_order"):
        route = "cmms_proposal"
    elif explicit != "auto":
        route = explicit
    elif re.match(r"^(?:per favore\s+)?(?:crea|apri|prepara|create|open|draft)\b", lower) and re.search(r"ordine|ordini|work.?order|\bodl\b", lower):
        route = "cmms_proposal"
    elif re.search(r"\b(stock|scorte|giacenza|magazzino|inventario|inventory|disponibil\w*)\b|cerca (?:il |i )?ricamb", lower):
        route = "inventory"
    elif re.search(r"ordini di lavoro|work.?orders?|\bcmms\b|\basset\b", lower) and not re.search(r"\b(chi|come|quando|devo|secondo)\b|document|manual", lower):
        route = "cmms_lookup"
    elif context.get("last_route") == "inventory" and (PART_CODE.search(text) or lower in {"e quello?", "e questo?", "lo stesso", "stesso ricambio"}):
        route = "inventory"
    elif len(text) < 8 or lower.rstrip(".!?") in {"sì", "si", "yes", "ok", "approvo", "ciao", "hello"}:
        route = "clarification"
    else:
        route = "document_qa"
    if route == "inventory":
        matches = list(dict.fromkeys(m.group().upper() for m in PART_CODE.finditer(text)))
        if len(matches) > 1 and not request.get("part_query"):
            return {"route": "clarification", "target_route": route, "request": request,
                    "reason": "Specifica un solo codice oppure una ricerca esplicita di ricambi simulati."}
        query = request.get("part_query") or (matches[0] if matches else None)
        if not query and lower in {"e quello?", "e questo?", "lo stesso", "stesso ricambio"}:
            query = context.get("last_part_query")
        if not query:
            return {"route": "clarification", "target_route": route, "request": request,
                    "reason": "Quale codice di magazzino/costruttore o termine vuoi cercare nel magazzino simulato?"}
        request["part_query"] = query
    if route == "cmms_lookup":
        assets = list(dict.fromkeys(m.group().upper() for m in ASSET_ID.finditer(text)))
        orders = list(dict.fromkeys(m.group().upper() for m in WO_ID.finditer(text)))
        if len(assets) > 1 or len(orders) > 1:
            return {"route": "clarification", "target_route": route, "request": request, "reason": "Specifica un solo asset o ordine simulato."}
        request["work_order_id"] = request.get("work_order_id") or (orders[0] if orders else None)
        request["asset_id"] = request.get("asset_id") or (assets[0] if assets else context.get("last_asset_id"))
        if not request["asset_id"] and not request["work_order_id"]:
            return {"route": "clarification", "target_route": route, "request": request,
                    "reason": "Indica l'asset simulato (per esempio SIM-ASSET-001) o l'ID dell'ordine."}
    if route == "cmms_proposal" and not request.get("work_order"):
        return {"route": "clarification", "target_route": route, "request": request,
                "reason": "Per proporre una bozza simulata invia work_order con asset_id, title e user_report; i ricambi richiedono codici di magazzino verificati. Nessun ordine è stato creato."}
    return {"route": route, "request": request, "reason": "Specifica una domanda documentale, un ricambio, un asset o una proposta strutturata."}
