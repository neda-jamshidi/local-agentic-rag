"""Document administration presentation; acceptance and activation stay in FastAPI."""
from __future__ import annotations

import base64

import streamlit as st

from local_rag.ui.client import BackendError
from local_rag.ui.text import literal_label


STATUS = {"queued": "In coda", "processing": "In elaborazione", "ready": "Pronto per l'attivazione",
          "active": "Attivo", "failed": "Elaborazione non riuscita", "duplicate": "Già presente",
          "superseded": "Superato da una revisione successiva", "historical": "Storico", "staged": "Non attivo"}


def _remember(job):
    st.session_state.admin_job_id = job["job_id"]
    st.query_params["admin_job"] = job["job_id"]
    st.session_state.admin_duplicate_job_id = job["job_id"] if job.get("duplicate", False) or job["status"] == "duplicate" else None
    st.session_state.admin_focus_job = job["job_id"]


def _post(call):
    try:
        with st.spinner("Invio al backend locale…"):
            job = call()
        _remember(job)
        st.session_state.pop("admin_error", None)
        st.session_state.pop("admin_uncertain", None)
    except BackendError as exc:
        st.session_state.admin_error = {"message": exc.message, "code": exc.code}
        if exc.uncertain:
            st.session_state.admin_uncertain = True
    st.rerun()


def _catalog(documents):
    st.subheader("Documenti e revisioni")
    if not documents:
        st.info("Nessun documento registrato.")
        return
    rows = []
    for family in documents:
        for version in family["versions"]:
            rows.append({"Documento": version["title"], "ID": family["document_id"],
                         "Revisione": version["revision"], "Lingua": version["language"],
                         "Caricato il (UTC)": version.get("uploaded_at") or "Non disponibile (preesistente)",
                         "Registrato il (UTC)": version["registered_at"],
                         "Stato": STATUS[version["status"]], "File": version["filename"]})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Le revisioni storiche restano conservate. Solo le revisioni della generazione attiva entrano nella ricerca corrente.")


def _upload(client, documents, disabled):
    st.subheader("Carica un documento")
    mode = st.radio("Tipo di caricamento", ["Nuovo documento", "Nuova revisione"],
                    key="admin_upload_mode", horizontal=True, disabled=disabled)
    selected_id = None
    if mode == "Nuova revisione":
        names = {item["document_id"]: item["title"] for item in documents}
        if not names:
            st.info("Registra prima un documento per poterne caricare una revisione.")
            return
        selected_id = st.selectbox("Documento da aggiornare", list(names), key="admin_document_id",
                                   format_func=lambda value: names[value] + " · " + value, disabled=disabled)
    with st.form("admin_upload_form"):
        upload = st.file_uploader("Documento PDF o Word (.docx)", type=["pdf", "docx"],
                                  key="admin_file", max_upload_size=10, disabled=disabled,
                                  help="Massimo 10 MiB. Il backend verifica il file e mantiene i dati locali.")
        title = st.text_input("Nome del documento", key="admin_title", max_chars=180, disabled=disabled)
        c1, c2 = st.columns(2)
        revision = c1.text_input("Revisione dichiarata", key="admin_revision", max_chars=60, disabled=disabled)
        language = c2.selectbox("Lingua", ["it", "en", "fr", "de", "es", "other"], key="admin_language", disabled=disabled,
                                format_func=lambda code: {"it": "Italiano", "en": "Inglese", "fr": "Francese",
                                                          "de": "Tedesco", "es": "Spagnolo", "other": "Altra / non determinata"}[code])
        scope = st.text_input("Ambito dichiarato", value="general", key="admin_scope", max_chars=120, disabled=disabled,
                              help="Es. un impianto, una macchina o general. Non determina automaticamente autorità o regole di sicurezza.")
        st.caption("L'autorità dei documenti caricati resta da verificare. L'indicizzazione non risolve riferimenti mancanti o conflitti e non approva procedure operative.")
        if st.form_submit_button("Carica ed elabora", type="primary", key="admin_upload_submit", disabled=disabled):
            if upload is None:
                st.error("Seleziona un file PDF o DOCX prima di inviare.")
            else:
                payload = {"filename": upload.name, "content_base64": base64.b64encode(upload.getvalue()).decode("ascii"),
                           "title": title, "revision": revision, "language": language, "document_id": selected_id,
                           "scope": scope, "authority": "unreviewed"}
                _post(lambda: client.admin_upload(payload))
    st.caption("L'elaborazione può richiedere alcuni minuti. Per BGE lascia LM Studio raggiungibile senza modelli caricati; gli indici attivi restano disponibili finché la nuova revisione non viene attivata.")


def _job(client, job, disabled):
    st.subheader("Stato dell'elaborazione")
    st.text(job["title"] + " · revisione " + job["revision"])
    st.caption(literal_label(f"{job['filename']} · lingua {job['language']} · caricamento (UTC): {job['uploaded_at']}"))
    st.progress(job["progress"], text=STATUS[job["status"]])
    st.text(job["message"])
    if job["status"] in {"queued", "processing"}:
        st.info("Elaborazione locale in corso. Premi Aggiorna stato per leggere l'avanzamento dal backend.")
    elif job["status"] == "ready":
        st.success("Estrazione e indicizzazione completate. La revisione non è ancora attiva.")
    elif job["status"] == "active":
        st.success("Revisione attiva. La ricerca corrente usa la generazione pubblicata dal backend.")
        if job.get("generation_id"):
            st.info("Dopo l'attivazione, le vecchie query in cache non valgono per la nuova generazione. Per la prima domanda disattiva «Solo domande in cache» nelle opzioni documentali; il backend calcolerà i nuovi vettori locali.")
    elif job["status"] == "failed":
        st.error("Elaborazione non riuscita. La revisione e gli indici precedentemente attivi rimangono disponibili.")
    elif job["status"] == "superseded":
        st.info("Questa revisione è storica; una revisione successiva è attiva.")
    if job["status"] == "duplicate" or st.session_state.get("admin_duplicate_job_id") == job["job_id"]:
        st.info("Caricamento già presente: nessuna copia o indicizzazione duplicata richiesta.")
    if job.get("warnings"):
        st.markdown("**Segnalazioni da verificare**")
        for warning in job["warnings"]:
            st.warning(literal_label(warning))
    with st.expander("Identificativi e dettaglio elaborazione"):
        st.json(job, expanded=False)
    if job["status"] == "ready":
        reviewed = st.checkbox("Ho letto le segnalazioni. L'attivazione rende la revisione ricercabile, ma non ne certifica l'autorità o la sicurezza.",
                               key="admin_ack_" + job["job_id"], disabled=disabled)
        st.caption("L'attivazione può invalidare le proposte CMMS ancora in attesa perché cambia il corpus documentale.")
        if st.button("Attiva revisione", type="primary", key="admin_activate_" + job["job_id"], disabled=disabled or not reviewed):
            _post(lambda: client.admin_activate(job["job_id"], acknowledge_warnings=True))
    elif job["status"] == "failed":
        if st.button("Riprova elaborazione", key="admin_retry_" + job["job_id"], disabled=disabled):
            _post(lambda: client.admin_retry(job["job_id"]))


def render_admin(client, sid, snapshot, disabled):
    """Render one additional page, without changing the other four workflows."""
    st.warning("Pannello Admin del prototipo · senza autenticazione o controllo dei ruoli. Utilizzare solo nell'ambiente locale di dimostrazione.")
    st.caption("I documenti caricati sono dati locali reali; l'etichetta SIMULATO si riferisce a magazzino, asset e ordini di lavoro.")
    refresh = st.button("Aggiorna stato", key="admin_refresh", disabled=disabled)
    try:
        catalog = client.admin_documents()
        jobs = client.admin_jobs()["jobs"]
    except BackendError as exc:
        st.error("Gestione documenti non disponibile. " + exc.message)
        return
    if refresh:
        st.session_state.pop("admin_error", None)
        st.session_state.pop("admin_uncertain", None)
        st.session_state.pop("admin_duplicate_job_id", None)
    if st.session_state.get("admin_error"):
        st.error(st.session_state.admin_error["message"])
        st.caption("Codice: " + st.session_state.admin_error["code"])
    uncertain = st.session_state.get("admin_uncertain", False)
    if uncertain:
        st.warning("Esito da verificare: controlla gli ultimi caricamenti e premi Aggiorna stato. L'operazione non viene ripetuta automaticamente.")
    _catalog(catalog["documents"])
    _upload(client, catalog["documents"], disabled or uncertain)
    st.divider()
    job_map = {item["job_id"]: item for item in jobs}
    remembered = st.query_params.get("admin_job") or st.session_state.get("admin_job_id")
    if remembered and remembered not in job_map:
        try:
            job_map[remembered] = client.admin_job(remembered)
        except BackendError as exc:
            st.warning("Il caricamento indicato nell'indirizzo non è disponibile. " + exc.message)
    if job_map:
        focus = st.session_state.pop("admin_focus_job", None)
        if focus in job_map:
            st.session_state.admin_selected_job = focus
        elif st.session_state.get("admin_selected_job") not in job_map:
            st.session_state.admin_selected_job = remembered if remembered in job_map else next(iter(job_map))
        selected = st.selectbox("Ultimi caricamenti", list(job_map), key="admin_selected_job",
                                format_func=lambda value: f"{job_map[value]['title']} · rev. {job_map[value]['revision']} · {STATUS[job_map[value]['status']]}")
        # Keep the URL aligned with an explicit selected record, without replaying a write.
        st.query_params["admin_job"] = selected
        st.session_state.admin_job_id = selected
        try:
            _job(client, client.admin_job(selected), disabled or uncertain)
        except BackendError as exc:
            st.error("Stato dell'elaborazione non disponibile. " + exc.message)
    else:
        st.info("Nessun caricamento amministrativo ancora registrato. I documenti iniziali restano disponibili nel catalogo.")
