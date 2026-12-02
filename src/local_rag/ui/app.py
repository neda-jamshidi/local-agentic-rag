"""Thin Streamlit UI: state, evidence and permission always come from FastAPI."""
from __future__ import annotations

import os
import re
import uuid

import streamlit as st

from local_rag.ui.client import BackendClient, BackendError
from local_rag.core.observability import event, log_context
from local_rag.ui.admin import render_admin
from local_rag.ui.text import literal_label

DEMO_QUESTION = "Quali informazioni sono disponibili nei documenti caricati?"
ROUTES = {"document_qa": "Documenti", "inventory": "Magazzino", "cmms_lookup": "CMMS",
          "cmms_proposal": "Proposta ordine", "clarification": "Chiarimento"}
PAGES = {"Assistente": ("Assistente tecnico", "Consulta i documenti. Trova i ricambi. Prepara una richiesta."),
         "Magazzino": ("Ricambi e disponibilità", "Identità documentate, giacenze e ubicazioni simulate."),
         "CMMS": ("Asset e ordini di lavoro", "Consulta il registro operativo simulato."),
         "Nuova richiesta": ("Prepara un ordine di lavoro", "Una segnalazione strutturata, da verificare prima di approvare."),
         "Gestione documenti (Admin)": ("Gestione documenti", "Carica documenti e gestisci le revisioni del corpus locale.")}


def make_client():
    """Single test seam; the running UI always communicates over loopback HTTP."""
    return BackendClient(os.environ.get("LOCAL_RAG_BACKEND_URL", "http://127.0.0.1:8000"))


def _style():
    # Static, local styling only. No user, document or model text enters HTML.
    st.markdown("""<style>
    .block-container {max-width:1180px;padding-top:2.2rem;padding-bottom:3rem}
    h1 {font-size:2.15rem!important;letter-spacing:-.045em;font-weight:700!important}
    h2 {font-size:1.45rem!important;letter-spacing:-.02em}
    h3 {font-size:1.12rem!important}
    [data-testid="stSidebar"] {border-right:1px solid #263d50}
    [data-testid="stSidebar"] .stCaption {color:#c3d0dd}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.3rem 0}
    [data-testid="stChatMessage"] {border:1px solid #dce4e9;border-radius:12px;background:white}
    [data-testid="stText"] {font-family:inherit;white-space:pre-wrap;line-height:1.6;font-size:1rem}
    [data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px}
    [data-testid="stMetricLabel"] {color:#566778}
    .brand {font-size:1.6rem;font-weight:800;letter-spacing:-.04em;color:#f1f8fc}
    .brand span {color:#52d1bd}
    .eyebrow {font-size:.72rem;font-weight:700;letter-spacing:.16em;color:#98b1c5;margin-top:.1rem;margin-bottom:2rem}
    .sim-banner {background:#fff5de;border:1px solid #ead6a5;border-radius:8px;padding:.65rem .9rem;color:#70551e;font-size:.83rem;margin:.8rem 0 1.2rem}
    .sim-banner strong {letter-spacing:.06em;margin-right:.6rem}
    .kicker {color:#567080;letter-spacing:.14em;font-size:.72rem;font-weight:700;margin-bottom:.3rem}
    </style>""", unsafe_allow_html=True)


def _switch_session(session_id):
    st.query_params["session"] = session_id
    for key in ("ui_error", "uncertain", "snapshot", "cmms_asset"):
        st.session_state.pop(key, None)
    st.rerun()


def _session():
    candidate = st.query_params.get("session")
    if not candidate:
        candidate = "demo-" + uuid.uuid4().hex[:16]
        st.query_params["session"] = candidate
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", candidate):
        st.error("Identificativo di sessione non valido. Rimuovi il parametro session dall'indirizzo.")
        st.stop()
    if st.session_state.get("active_session") != candidate:
        for key in ("ui_error", "uncertain", "snapshot", "cmms_asset"):
            st.session_state.pop(key, None)
        st.session_state.active_session = candidate
    return candidate


def _error(exc):
    event("ui.error_presented", level="WARNING", code=exc.code, status_code=exc.status_code, uncertain=exc.uncertain)
    st.session_state.ui_error = {"message": exc.message, "code": exc.code,
                                "status": exc.status_code, "uncertain": exc.uncertain}
    if exc.uncertain:
        st.session_state.uncertain = True


def _post(call):
    try:
        with st.spinner("Elaborazione in corso. Attendi la risposta del backend…"):
            call()
        st.session_state.pop("ui_error", None)
        st.session_state.pop("uncertain", None)
    except BackendError as exc:
        _error(exc)
    st.rerun()


def _chat(client, sid, message, **fields):
    _post(lambda: client.chat({"session_id": sid, "message": message,
                              "use_qwen": st.session_state.get("use_qwen", False),
                              "cache_only": st.session_state.get("cache_only", False), **fields}))


def _sidebar(sid):
    with st.sidebar:
        st.markdown('<div class="brand">LOCAL<span> RAG</span></div><div class="eyebrow">ASSISTENTE DOCUMENTALE</div>', unsafe_allow_html=True)
        page = st.radio("Area di lavoro", list(PAGES), key="workspace")
        st.divider()
        st.caption("SESSIONE PERSISTENTE")
        st.code(sid, language=None)
        st.caption("Conserva questo indirizzo per ritrovare conversazione e approvazioni.")
        c1, c2 = st.columns(2)
        if c1.button("Aggiorna", key="refresh_session", width="stretch"):
            # Read-back resolves a transport ambiguity without replaying a POST.
            st.session_state["refresh_requested"] = True
        if c2.button("Nuova", key="new_session", width="stretch"):
            _switch_session("demo-" + uuid.uuid4().hex[:16])
        with st.expander("Riprendi una sessione"):
            with st.form("restore_form"):
                target = st.text_input("ID sessione", key="session_restore", max_chars=100)
                if st.form_submit_button("Riprendi", key="restore_session"):
                    if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", target):
                        _switch_session(target)
                    else:
                        st.error("Usa lettere, numeri, trattini o underscore (1–100 caratteri).")
        with st.expander("Opzioni documentali"):
            st.toggle("Solo domande in cache", value=False, key="cache_only",
                      help="Disattivato per impostazione iniziale: usa la cache quando disponibile, altrimenti calcola localmente i vettori mancanti ed esegue la ricerca ibrida. Attiva solo per impedire il caricamento del modello su una domanda non in cache.")
            st.toggle("Candidato Qwen3", value=False, key="use_qwen",
                      help="Sperimentale e facoltativo. Il candidato e i suoi controlli sono mostrati nel pannello diagnostico dell’ultima richiesta; non sostituiscono la risposta verificata e non autorizzano interventi.")
            st.caption("Qwen3 è spento per impostazione iniziale. Restano attivi i controlli del backend e i limiti di memoria.")
            if st.session_state.use_qwen or not st.session_state.cache_only:
                st.caption("Le domande nuove vengono elaborate automaticamente in locale. Lascia il server di LM Studio raggiungibile, senza modelli caricati in memoria; una prima ricerca può richiedere alcuni minuti.")
        st.divider()
        st.caption("Prototipo locale · documenti privati\n\nLe bozze non autorizzano attività manutentive.")
    return page


def _citation_label(citation, index=1):
    pages = citation.get("pages") or ([citation["page"]] if citation.get("page") else [])
    location_label = "pagina " + (", ".join(map(str, pages)) or "non indicata")
    if citation.get("document_format") == "docx":
        labels = []
        for location in citation.get("locations", []):
            parts = []
            if location.get("section"):
                parts.append("sezione " + str(location["section"]))
            if location.get("kind") == "paragraph" and location.get("paragraph"):
                parts.append("paragrafo " + str(location["paragraph"]))
            elif location.get("kind") == "table" and location.get("table"):
                parts.append("tabella " + str(location["table"]))
                if location.get("row"):
                    parts.append("riga " + str(location["row"]))
            if parts:
                label = ", ".join(parts)
                if label not in labels:
                    labels.append(label)
        location_label = "; ".join(labels) or "riferimento strutturale non disponibile"
    return (f"{citation.get('card_id', citation.get('citation_id', f'Fonte {index}'))} · "
             f"{citation.get('document_id', 'Documento')} · revisione {citation.get('revision', 'vedi versione')} · "
             f"{location_label}")


def _citation(citation, excerpt=None, index=1, *, metadata_only=False):
    with st.expander(literal_label(_citation_label(citation, index))):
        st.text(citation.get("filename") or citation.get("title") or citation.get("document_id", "Fonte"))
        if citation.get("title"):
            st.caption(literal_label(citation["title"]))
        if citation.get("document_format") == "docx":
            st.caption("Documento Word: riferimenti a sezioni, paragrafi e tabelle; nessuna pagina fisica assegnata.")
        original = None
        if not metadata_only:
            original = excerpt if excerpt is not None else "\n".join(
                row.get("source_text", "") for row in citation.get("source_segments", []))
            original = original or citation.get("source_text")
        if original:
            st.caption("Estratto originale · la lingua e il testo della fonte sono preservati")
            st.text(original)
        elif metadata_only or citation.get("purpose") in {"conflict", "escalation"}:
            st.caption("Riferimento documentale del controllo di sicurezza; non è un estratto operativo.")
        else:
            st.text("Nessun estratto restituito dal backend.")
        st.caption("Versione e impronta della fonte")
        st.code(citation.get("version_id", "—"), language=None, wrap_lines=True)
        if citation.get("sha256"):
            st.code(citation["sha256"], language=None, wrap_lines=True)


def _blocked_answer(answer):
    """Explain a backend block without exposing withheld steps or granting approval."""
    limitations = answer.get("limitations") or []
    if not isinstance(limitations, list):
        limitations = [str(limitations)]
    # Recognize the existing worker diagnostic, including saved conversation
    # responses. This changes presentation only: no retry, model load or toggle.
    cache_miss = "retrieve stage failed: Exact query embedding is not cached for this model, generation and settings"
    memory_block = "retrieve stage failed: Unload LM Studio models before BGE inference:"
    if (answer.get("status") == "abstained" and answer.get("mode") == "pipeline_failure"
            and any(isinstance(item, str) and item.startswith(memory_block) for item in limitations)):
        st.warning("Ricerca non completata: un modello è già caricato in LM Studio.")
        st.text("Questa ricerca richiede BGE-M3. Il controllo di memoria impedisce di caricarlo insieme a un altro modello sul laptop da 8 GB.")
        st.markdown("**Come riprovare**")
        st.text("In LM Studio, usa Unload/Eject per liberare dalla memoria il modello caricato. Non eliminare i file del modello. Lascia il server locale attivo e invia di nuovo la domanda.")
        st.caption("Disattivare «Candidato Qwen3» nell'interfaccia non libera un modello già caricato manualmente in LM Studio.")
        st.info("Questo è un limite delle risorse locali. I controlli documentali non sono stati completati e tutti i vincoli di sicurezza restano attivi.")
        with st.expander("Dettaglio diagnostico del backend"):
            for limitation in limitations:
                st.text(str(limitation))
        return
    if (answer.get("status") == "abstained" and answer.get("mode") == "pipeline_failure"
            and cache_miss in limitations):
        st.warning("Ricerca non completata: questa richiesta non è disponibile nella cache corrente.")
        st.text("La richiesta è stata eseguita con «Solo domande in cache». Manca il risultato salvato per il testo della domanda o per una sua espansione di ricerca.")
        st.markdown("**Come riprovare**")
        st.text("Le virgolette isolate ai bordi e gli spazi esterni sono normalizzati automaticamente per la ricerca. Un testo diverso, una nuova versione dell'indice o altre impostazioni possono richiedere un nuovo calcolo.")
        st.text("Per una domanda nuova o modificata, apri «Opzioni documentali» nella barra laterale e disattiva «Solo domande in cache».")
        st.text("In questo caso, lascia «Candidato Qwen3» disattivato e il server locale di LM Studio raggiungibile, senza modelli caricati in memoria. Invia di nuovo la domanda: il calcolo locale può richiedere alcuni minuti.")
        st.info("Questo tentativo si è fermato prima dei controlli documentali. Riprovare la ricerca non risolve eventuali conflitti di sicurezza: tutti i controlli restano attivi.")
        with st.expander("Dettaglio diagnostico del backend"):
            for limitation in limitations:
                st.text(str(limitation))
        return
    details = answer.get("blocked_details")
    details = details if isinstance(details, dict) else {}
    policies = [row for row in answer.get("policy_citations", []) if isinstance(row, dict)]
    shown = set()

    def show_references(rows):
        for index, citation in enumerate(rows, 1):
            identifier = citation.get("citation_id")
            # Keep source locations visible even when the detail panel is closed.
            st.text(_citation_label(citation, index))
            st.text(citation.get("filename") or citation.get("title") or citation.get("document_id", "Fonte"))
            if identifier not in shown:
                _citation(citation, index=index, metadata_only=True)
                shown.add(identifier)

    if answer.get("status") == "conflict":
        st.warning("Procedura bloccata: le fonti contengono istruzioni incompatibili.")
    elif answer.get("mode") == "pipeline_failure":
        st.warning("Risposta non disponibile: i controlli della pipeline non sono stati completati.")
    else:
        st.warning("Risposta sospesa: le verifiche non consentono di fornire una risposta completa e verificata.")

    st.markdown("**Perché la risposta è bloccata**")
    displayed_conflicts = 0
    conflicts = details.get("conflicts", [])
    for conflict in conflicts if isinstance(conflicts, list) else []:
        if not isinstance(conflict, dict) or not isinstance(conflict.get("description"), str):
            continue
        identifiers = conflict.get("citation_ids", [])
        if not isinstance(identifiers, list):
            continue
        sources = [c for c in policies if c.get("citation_id") in identifiers
                   and c.get("purpose") == "conflict"
                   and c.get("policy_ref") == conflict.get("conflict_id")]
        if not sources or not conflict["description"]:
            continue
        st.text(conflict["description"])
        if isinstance(conflict.get("governing_source"), str) and conflict["governing_source"]:
            st.text("Fonte prevalente secondo le regole documentali: " + conflict["governing_source"])
        show_references(sources)
        displayed_conflicts += 1
    if not displayed_conflicts:
        if answer.get("status") == "conflict":
            st.text("Questa risposta non contiene il dettaglio del confronto tra le fonti. I vincoli e i riferimenti disponibili sono riportati qui sotto.")
        elif answer.get("mode") == "pipeline_failure":
            st.text("Non è stato possibile completare la verifica locale; questo esito non dimostra un conflitto tra le fonti.")
        else:
            st.text("Il backend ha sospeso la risposta. Di seguito sono riportate le informazioni mancanti e i limiti disponibili.")

    st.markdown("**Informazioni mancanti e limiti**")
    missing = details.get("missing_references", [])
    for item in missing if isinstance(missing, list) else []:
        if not isinstance(item, dict):
            continue
        st.text("Riferimento " + ("obbligatorio " if item.get("mandatory") is True else "")
                + "non disponibile: " + str(item.get("description") or item.get("unit_id") or "non indicato"))
        if item.get("reason"):
            st.text(str(item["reason"]))
        st.caption("Il contenuto mancante non è disponibile per la verifica: non vengono attribuite pagine o istruzioni a questa fonte.")
    for limitation in limitations:
        st.text(str(limitation))
    if not missing and not limitations:
        st.text("Il backend non ha fornito altri dettagli sulle informazioni mancanti.")
    if answer.get("status") == "conflict":
        st.info("Fornire le informazioni mancanti non risolve il conflitto tra le fonti. Il blocco resta attivo finché i controlli documentali non risultano soddisfatti.")

    escalations = answer.get("escalation")
    escalations = [row for row in escalations if isinstance(row, dict)] if isinstance(escalations, list) else []
    if escalations:
        st.markdown("**Verifica umana richiesta**")
        for index, escalation in enumerate(escalations):
            st.text("Referente: " + str(escalation.get("role") or "non specificato dal backend"))
            st.text("Quando e perché: " + str(escalation.get("reason") or "motivazione non specificata dal backend"))
            show_references([c for c in policies if c.get("purpose") == "escalation"
                             and c.get("policy_ref") == str(index)])
        st.caption("La verifica umana deve chiarire i punti segnalati prima di una procedura eseguibile. Un'approvazione in questa interfaccia non risolve il blocco documentale.")
    else:
        st.markdown("**Verifica umana**")
        st.text("Il backend non ha indicato un referente o una condizione di escalation per questa risposta.")

    remaining = [c for c in policies if c.get("citation_id") not in shown]
    if remaining:
        st.markdown("**Riferimenti documentali del blocco**")
        show_references(remaining)
    st.caption("Questa spiegazione non è una procedura operativa né un'autorizzazione all'intervento.")
    if answer.get("reason"):
        with st.expander("Dettaglio diagnostico del backend"):
            st.text(str(answer["reason"]))


def _answer(answer):
    if not answer:
        return
    retrieval_notice = answer.get("retrieval_notice")
    if isinstance(retrieval_notice, dict) and retrieval_notice.get("mode") == "lexical_fallback":
        st.info("Ricerca eseguita con BM25: la ricerca semantica non è disponibile per questa richiesta. La copertura può essere più limitata; restano attivi tutti i controlli su fonti, citazioni e sicurezza.")
        if retrieval_notice.get("reason"):
            with st.expander("Dettagli della ricerca"):
                st.text(str(retrieval_notice["reason"]))
    if answer.get("status") in {"conflict", "abstained", "blocked"}:
        _blocked_answer(answer)
        return
    st.text(answer.get("answer_it", ""))
    excerpts = answer.get("excerpts") or []
    citations = answer.get("citations") or []
    if excerpts or citations:
        st.markdown("**Fonti e passaggi originali**")
        if excerpts:
            for i, row in enumerate(excerpts, 1):
                _citation(row.get("citation", {}), row.get("text"), i)
        else:
            for i, row in enumerate(citations, 1):
                _citation(row, index=i)
    policies = answer.get("policy_citations") or []
    if policies:
        with st.expander("Riferimenti per i controlli di sicurezza"):
            for i, row in enumerate(policies, 1):
                _citation(row, index=i)
    limitations = answer.get("limitations") or []
    if limitations:
        with st.expander("Limiti della risposta"):
            for text in limitations:
                st.text(str(text))


def _part(part):
    with st.container(border=True):
        st.text(part["description"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Codice magazzino", part.get("warehouse_code") or "Non associato")
        c2.metric("Giacenza simulata", "Non nota" if part.get("stock_quantity") is None else str(part["stock_quantity"]))
        c3.metric("Ubicazione simulata", part.get("warehouse_location") or "Non nota")
        st.caption("Codice costruttore: " + (part.get("manufacturer_code") or "—") +
                   " · Prodotto approvato: " + (part.get("approved_product") or "—"))
        with st.expander("Provenienza dell'identità del ricambio"):
            for row in part.get("identity_provenance", []):
                _citation(row)


def _order(order):
    with st.container(border=True):
        st.markdown("**Bozza di ordine · SIMULATO**")
        st.code(order["work_order_id"], language=None)
        payload = order["payload"]
        st.text(payload["title"])
        st.text(payload["user_report"])
        priority = {"low": "bassa", "normal": "normale", "high": "alta"}[payload["priority"]]
        st.caption(f"Asset: {payload['asset_id']} · Priorità: {priority} · Stato: bozza")
        with st.expander("Dettaglio ordine"):
            st.json(order, expanded=False)


def _tool(result):
    if not result:
        return
    st.caption("DATI OPERATIVI SIMULATI")
    status = result.get("status")
    if status == "out_of_stock":
        st.warning("Ricambio noto · giacenza zero. Nessuna disponibilità simulata.")
    elif status == "unknown_part":
        st.warning("Ricambio sconosciuto. La disponibilità non è determinabile; non significa giacenza zero.")
    elif status == "unknown_stock":
        st.warning("Ricambio documentato · giacenza non nota.")
    elif status in {"unknown_asset", "unknown_work_order"}:
        st.warning("Asset o ordine non presente nel registro simulato.")
    elif status == "no_matches":
        st.info("Nessun ricambio corrispondente nel catalogo documentato.")
    elif status == "in_stock":
        st.success("Ricambio disponibile nel magazzino simulato.")
    for part in result.get("parts", []):
        _part(part)
    if result.get("part"):
        _part(result["part"])
    if result.get("asset"):
        asset = result["asset"]
        st.text(asset["name"])
        st.caption(f"{asset['asset_id']} · {asset['equipment']} · {asset['site_context']}")
        st.caption("Associazione sintetica per la demo; non è una matricola documentata.")
    if "work_orders" in result:
        st.caption(f"{len(result['work_orders'])} ordini simulati per {result['asset_id']}")
        for order in result["work_orders"]:
            _order(order)
    if result.get("work_order"):
        _order(result["work_order"])
    if "work_order_id" in result:
        _order(result)


def _response(response):
    with log_context(request_id=response.get("request_id"), session_id=response.get("session_id")):
        event("ui.response_presented", level="DEBUG", route=response.get("route"), status=response.get("status"), answer_status=(response.get("answer") or {}).get("status"), generated=(response.get("answer") or {}).get("generated"))
    st.caption(ROUTES.get(response.get("route"), "Agente"))
    status = response.get("status")
    if status == "blocked":
        if response.get("route") == "document_qa":
            st.error("Risposta bloccata dai controlli documentali.")
        else:
            st.error("Proposta bloccata dai controlli di sicurezza. Nessun ordine creato.")
    elif status == "rejected":
        st.info("Proposta rifiutata. Nessun ordine creato.")
    elif status == "expired":
        st.warning("Proposta scaduta. Prepara una nuova richiesta se ancora necessaria.")
    elif status == "pending_approval":
        st.info("Proposta salvata. È richiesta una decisione esplicita nel pannello di approvazione.")
    elif status == "clarification_required":
        st.info("Serve un chiarimento prima di continuare.")
    elif status == "recovery_required":
        st.warning("Elaborazione interrotta. Recupera il checkpoint per continuare.")
    if (status == "blocked" and response.get("answer")
            and response["answer"].get("status") not in {"conflict", "abstained", "blocked"}):
        st.caption("Verifica i riferimenti documentali e i requisiti necessari con il responsabile prima di riprovare.")
        with st.expander("Motivazione originale restituita dal backend"):
            _answer(response["answer"])
    else:
        _answer(response.get("answer"))
    _tool(response.get("tool_result"))
    if response.get("error"):
        st.error("Il backend non ha completato la richiesta.")
        if response.get("route") == "document_qa" and st.session_state.get("cache_only", False):
            st.caption("Se la domanda non è in cache, disattiva «Solo domande in cache» nelle opzioni documentali e verifica che LM Studio sia pronto. Consulta il dettaglio prima di riprovare.")
        with st.expander("Dettaglio errore"):
            st.json(response["error"])


def _approval(client, sid, latest, unavailable):
    proposal = latest.get("proposal") or {}
    if latest.get("status") == "recovery_required":
        st.warning("Il checkpoint contiene un'elaborazione interrotta. Il recupero non esprime un'approvazione.")
        if st.button("Recupera elaborazione", key="recover_checkpoint", disabled=unavailable):
            _post(lambda: client.recover(sid))
    if latest.get("status") != "pending_approval":
        return
    with st.container(border=True):
        st.subheader("Approvazione richiesta")
        st.warning("Effetto: creazione di una sola bozza simulata. Non autorizza manutenzione, avvio macchina o prenotazione ricambi.")
        st.caption("Payload esatto ricevuto dal backend · nessun campo viene modificato all'approvazione")
        st.json(proposal["payload"], expanded=True)
        st.caption(f"Scadenza (UTC): {proposal['expires_at']} · Proposta: {proposal['proposal_id']}")
        with st.expander("Evidenze e identificativo del payload"):
            st.code(proposal["payload_hash"], language=None, wrap_lines=True)
            st.json(proposal["evidence"], expanded=False)
            st.text(proposal["effect"])
        pid = proposal["proposal_id"]
        reviewed = st.checkbox("Ho letto il payload esatto e approvo solo la creazione della bozza simulata.",
                               key="review_" + pid, disabled=unavailable)
        c1, c2 = st.columns(2)
        if c1.button("Approva bozza simulata", type="primary", key="approve_" + pid,
                     disabled=unavailable or not reviewed, width="stretch"):
            _post(lambda: client.decide(pid, sid, proposal["payload_hash"], "approve"))
        if c2.button("Rifiuta proposta", key="reject_" + pid, disabled=unavailable, width="stretch"):
            _post(lambda: client.decide(pid, sid, proposal["payload_hash"], "reject"))


def _trace(client, sid, latest):
    if not latest.get("request_id"):
        return
    try:
        trace = client.trace(sid, latest["request_id"])
    except BackendError as exc:
        st.warning("Traccia e diagnostica Qwen3 non disponibili. " + exc.message)
        return
    if trace.get("generation_diagnostics") is not None:
        from local_rag.ui.generation import render_generation_diagnostics
        st.caption("Diagnostica dell’ultima richiesta · " + latest["request_id"])
        render_generation_diagnostics(trace["generation_diagnostics"])
    with st.expander("Traccia di esecuzione LangGraph"):
        st.caption("Ultima richiesta della sessione · " + latest["request_id"])
        st.caption("Percorso selezionato: " + ROUTES.get(trace.get("route"), str(trace.get("route"))))
        st.code(" → ".join(trace.get("nodes", [])) or "Nessun nodo completato", language=None, wrap_lines=True)
        if trace.get("next_nodes"):
            st.caption("Prossimo nodo / pausa: " + ", ".join(trace["next_nodes"]))
        calls = trace.get("tool_calls", [])
        if calls:
            st.markdown("**Chiamate effettive agli strumenti**")
            for event in calls:
                st.json(event, expanded=False)
        else:
            st.caption("Nessuna chiamata a strumenti operativi registrata per questa richiesta.")
        st.markdown("**Eventi del grafo**")
        st.json(trace.get("graph_events", []), expanded=False)
        if trace.get("audit_truncated"):
            st.caption("Vista limitata agli eventi recenti. Il registro completo è conservato dal backend.")


def _assistant(client, sid, snapshot, disabled):
    turns = snapshot.get("turns", [])
    if not turns:
        with st.container(border=True):
            st.subheader("Da dove iniziamo?")
            st.text("Fai una domanda sui documenti o consulta un ricambio. Per creare una bozza usa il modulo Nuova richiesta.")
            st.caption("I documenti e i modelli restano sul computer. Nessun contenuto sorgente è incluso nel repository.")
            if st.button("Consulta i documenti locali", key="example_qa", disabled=disabled):
                _chat(client, sid, DEMO_QUESTION, intent="document_qa")
    def show(turn):
        with st.chat_message("user", avatar=":material/person:"):
            st.text(turn["message"])
        with st.chat_message("assistant", avatar=":material/precision_manufacturing:"):
            _response(turn["response"])
    if len(turns) > 6:
        with st.expander(f"Messaggi precedenti ({len(turns) - 6} richieste)"):
            for turn in turns[:-6]:
                show(turn)
    for turn in turns[-6:]:
        show(turn)
    message = st.chat_input("Chiedi ai documenti o consulta un codice ricambio…", key="chat_message",
                            max_chars=2000, disabled=disabled)
    if message:
        _chat(client, sid, message)


def _last_for(snapshot, route):
    return next((row["response"] for row in reversed(snapshot.get("turns", []))
                 if row["response"].get("route") == route), None)


def _inventory(client, sid, snapshot, disabled):
    with st.form("inventory_form"):
        query = st.text_input("Codice magazzino / costruttore o descrizione", key="inventory_query", max_chars=120,
                              placeholder="Inserisci un codice o una descrizione del tuo catalogo locale", disabled=disabled)
        st.caption("Il backend interpreta il codice o il testo e sceglie lo strumento di ricerca.")
        if st.form_submit_button("Cerca in magazzino", key="inventory_submit", type="primary", disabled=disabled):
            _chat(client, sid, "Ricerca in magazzino: " + query, intent="inventory", part_query=query)
    result = _last_for(snapshot, "inventory")
    if result:
        _response(result)
    else:
        st.info("Cerca un ricambio per vedere disponibilità, ubicazione e fonte del codice.")


def _cmms(client, sid, snapshot, disabled):
    with st.form("cmms_form"):
        mode = st.selectbox("Consulta", ["Asset e ordini", "Ordine specifico"], key="cmms_mode", disabled=disabled)
        identifier = st.text_input("Identificativo", value="SIM-ASSET-001", key="cmms_identifier", max_chars=80, disabled=disabled)
        if st.form_submit_button("Consulta CMMS", key="cmms_submit", type="primary", disabled=disabled):
            fields = {"asset_id" if mode == "Asset e ordini" else "work_order_id": identifier}
            _chat(client, sid, "Consulta CMMS: " + identifier, intent="cmms_lookup", **fields)
    result = _last_for(snapshot, "cmms_lookup")
    if result:
        tool = result.get("tool_result") or {}
        if tool.get("asset_id") and tool.get("status") != "unknown_asset":
            try:
                _tool(client.asset(tool["asset_id"]))
            except BackendError as exc:
                st.warning("Anagrafica asset non disponibile. " + exc.message)
        _response(result)
    else:
        st.info("Il registro contiene l'asset dimostrativo SIM-ASSET-001 e l'ordine iniziale SIM-WO-SEED-001.")


def _work_order(client, sid, snapshot, disabled):
    st.info("Descrivi ciò che è stato osservato. La segnalazione non costituisce una diagnosi o una procedura verificata.")
    with st.form("work_order_form"):
        c1, c2 = st.columns([2, 1])
        asset = c1.text_input("Asset", value="SIM-ASSET-001", key="wo_asset", max_chars=64, disabled=disabled)
        priority = c2.selectbox("Priorità", ["Normale", "Bassa", "Alta"], key="wo_priority", disabled=disabled)
        title = st.text_input("Titolo della segnalazione", key="wo_title", max_chars=160, disabled=disabled)
        report = st.text_area("Osservazione dell'operatore", key="wo_report", max_chars=2000, height=130, disabled=disabled)
        parts = st.text_input("Codici magazzino, separati da virgole (facoltativo)", key="wo_parts", max_chars=150, disabled=disabled)
        dependent = st.toggle("La richiesta dipende da evidenze documentali", key="wo_evidence", value=False, disabled=disabled)
        question = st.text_input("Domanda da verificare nei documenti", key="wo_question", max_chars=1000, disabled=disabled,
                                 help="Obbligatoria per richieste dipendenti da evidenze. Il backend verifica conflitti e riferimenti mancanti.")
        st.caption("I controlli di sicurezza restano attivi anche se l'opzione documentale non è selezionata.")
        if st.form_submit_button("Prepara anteprima", key="wo_submit", type="primary", disabled=disabled):
            payload = {"asset_id": asset, "title": title, "user_report": report,
                       "warehouse_codes": [value.strip() for value in parts.split(",")] if parts.strip() else [],
                       "priority": {"Normale": "normal", "Bassa": "low", "Alta": "high"}[priority],
                       "evidence_dependent": dependent, "evidence_question": question or None}
            _chat(client, sid, "Prepara una bozza simulata: " + title, intent="cmms_proposal", work_order=payload)
    result = _last_for(snapshot, "cmms_proposal")
    if result and result.get("status") != "pending_approval":
        _response(result)


def main():
    st.set_page_config(page_title="Local Agentic RAG · Assistente manutenzione", page_icon="⚙", layout="wide",
                       initial_sidebar_state="expanded", menu_items={"About": "Local Agentic RAG — prototipo locale con dati operativi simulati."})
    _style()
    sid = _session()
    page = _sidebar(sid)
    st.markdown('<div class="kicker">LOCAL AGENTIC RAG / OPERAZIONI</div>', unsafe_allow_html=True)
    st.title(PAGES[page][0])
    st.caption(PAGES[page][1])
    st.markdown('<div class="sim-banner"><strong>AMBIENTE DIMOSTRATIVO</strong> Magazzino, asset e ordini di lavoro sono SIMULATI.</div>', unsafe_allow_html=True)
    try:
        client = make_client()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    with client:
        available = False
        snapshot = {"session_id": sid, "turns": [], "latest": None}
        try:
            health = client.health()
            if health.get("corpus_ready") is False:
                st.info("Workspace vuoto: apri Gestione documenti per aggiungere i tuoi PDF o DOCX. La ricerca richiede modelli locali e un indice attivato; nessun dato è incluso nel codice.")
            try:
                snapshot = client.conversation(sid)
            except BackendError as exc:
                if exc.status_code != 404:
                    raise
            available = True
            st.session_state.snapshot = snapshot
            if st.session_state.pop("refresh_requested", False):
                st.session_state.pop("ui_error", None)
                st.session_state.pop("uncertain", None)
        except BackendError as exc:
            st.error("Backend non disponibile. Avvia il servizio locale, poi premi Aggiorna.")
            st.caption(exc.message)
        latest = snapshot.get("latest") or {}
        if available:
            st.caption("● Backend locale connesso · " + ("Sessione salvata in SQLite" if latest else "Sessione pronta"))
        else:
            st.caption("○ Connessione al backend non disponibile")
        st.caption("Gli estratti non sono procedure complete. L'approvazione crea solo una bozza e non autorizza interventi.")
        error = st.session_state.get("ui_error")
        if error:
            st.error(error["message"])
            with st.expander("Dettaglio tecnico"):
                st.text(f"{error['code']} · HTTP {error['status'] or 'non ricevuto'}")
        uncertain = st.session_state.get("uncertain", False)
        if uncertain:
            st.warning("Esito da verificare. Premi Aggiorna per leggere lo stato salvato prima di continuare. La richiesta non viene reinviata automaticamente.")
        unavailable = not available or uncertain
        _approval(client, sid, latest, unavailable)
        disabled = unavailable or latest.get("status") in {"pending_approval", "recovery_required"}
        if disabled and available and not uncertain:
            st.caption("Le nuove richieste sono sospese finché la proposta o il recupero non sono risolti.")
        if page == "Gestione documenti (Admin)":
            render_admin(client, sid, snapshot, unavailable)
        else:
            {"Assistente": _assistant, "Magazzino": _inventory, "CMMS": _cmms, "Nuova richiesta": _work_order}[page](client, sid, snapshot, disabled)
        if available:
            _trace(client, sid, latest)


if __name__ == "__main__":
    main()
