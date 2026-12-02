"""Display recorded Qwen diagnostics without promoting them to verified advice."""
from __future__ import annotations

import streamlit as st

from local_rag.agentic.generation_diagnostics import validate_generation_diagnostics


_STATES = {
    "unavailable": "Diagnostica non disponibile",
    "skipped": "Generazione non eseguita",
    "generation_failed": "Generazione non riuscita",
    "rejected": "Candidato respinto dai controlli",
    "candidate": "Candidato disponibile per revisione",
}
_CHECKS = {"passed": "superati", "failed": "non superati", "not_run": "non eseguiti"}


def render_generation_diagnostics(diagnostics):
    """Render only the backend's bounded, session-owned diagnostic projection.

    A generated candidate stays separate from the verified answer. Invalid or
    rejected candidate text is never displayed, even in the diagnostic panel.
    Viewing this function performs no retrieval, inference, approval or retry.
    """
    if diagnostics is None:
        return
    try:
        validate_generation_diagnostics(diagnostics)
    except ValueError:
        st.warning("Diagnostica Qwen3 non disponibile: formato non valido. La risposta verificata resta invariata.")
        return
    if not diagnostics["requested"]:
        return

    with st.expander("Candidato Qwen3 · diagnostica sperimentale", expanded=True):
        st.warning("Questa sezione è sperimentale: il candidato non è una risposta verificata, un consiglio operativo o una procedura autorizzata.")
        st.caption("La risposta principale resta il fallback estrattivo verificato. Aprire questo pannello non avvia una nuova chiamata al modello.")
        st.text("Stato: " + _STATES[diagnostics["state"]])
        attempted = diagnostics["inference_attempted"]
        st.text("Chiamata di generazione al modello: " + (
            "eseguita o tentata" if attempted is True else
            "non eseguita" if attempted is False else
            "non determinabile dai dati registrati"))
        if (diagnostics["state"] == "generation_failed" and attempted is False
                and any("Unload LM Studio models before BGE inference" in reason
                        for reason in diagnostics["reasons"])):
            st.info("LM Studio ha già un modello caricato. Il controllo di caricamento ha fermato Qwen3 prima della generazione; nessuna risposta generata è stata respinta.")

        checks = diagnostics["validation"]
        st.text("Controlli meccanici (JSON, numeri e identificatori): " + _CHECKS[checks["mechanical"]])
        st.text("Controlli sulle citazioni: " + _CHECKS[checks["citations"]])
        st.text("Controlli di sicurezza sul candidato: " + _CHECKS[checks["safety"]])
        if "source_grounding" in checks:
            st.text("Filtro sulle parafrasi di sicurezza: " + _CHECKS[checks["source_grounding"]])
            st.caption("Per accesso ai ripari o negazioni relative all'isolamento manca una verifica fattuale indipendente. "
                       "Il testo generato resta nascosto; sono disponibili gli estratti originali verificati. "
                       "Questo filtro attuale non modifica i risultati storici registrati.")
        if "evidence_coverage" in checks:
            st.text("Copertura dei requisiti DPI obbligatori: " + _CHECKS[checks["evidence_coverage"]])
            st.caption("Il controllo richiede fonti e passaggi completi per DPI di base e aggiuntivi, "
                       "incluse condizioni, qualificazioni e alternative. È un controllo limitato di copertura: "
                       "non certifica la completezza generale o il supporto fattuale di una parafrasi.")
        if "scope" in checks:
            st.text("Controlli sull’ambito della domanda: " + _CHECKS[checks["scope"]])
            st.caption("Il controllo sull’ambito usa regole limitate e non certifica la pertinenza completa.")
        else:
            st.caption("Ambito della domanda: controllo non registrato in questa esecuzione.")
        st.text("Supporto fattuale: non verificato indipendentemente.")
        st.caption("Il superamento dei controlli automatici non certifica la correttezza o la completezza della parafrasi.")

        can_show = (diagnostics["state"] == "candidate"
                    and diagnostics["text_withheld"] is False
                    and all(checks[key] == "passed" for key in ("mechanical", "citations", "safety"))
                    and ("scope" not in checks or checks["scope"] == "passed"))
        can_show = can_show and ("source_grounding" not in checks or checks["source_grounding"] == "passed")
        can_show = can_show and ("evidence_coverage" not in checks or checks["evidence_coverage"] == "passed")
        if can_show:
            st.caption("Testo generato · candidato da revisionare")
            # Plain text prevents generated Markdown, HTML or links from acting
            # as UI instructions or appearing as verified source citations.
            st.text(diagnostics["candidate_text"])
            st.text("ID delle evidenze del candidato: " + ", ".join(diagnostics["evidence_ids"]))
            st.caption("Gli ID appartengono al candidato; non sostituiscono le citazioni della risposta verificata.")
        elif diagnostics["text_withheld"]:
            st.info("Il testo candidato resta nascosto perché i controlli richiesti non sono stati superati o completati.")
        else:
            st.info("Nessun testo candidato disponibile per questa richiesta.")
        if diagnostics["reasons"]:
            st.caption("Motivi registrati dal backend")
            for reason in diagnostics["reasons"]:
                st.text(reason)
