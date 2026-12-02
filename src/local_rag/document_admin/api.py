"""Prototype admin HTTP endpoints; no production authentication is implied."""
from __future__ import annotations

import threading
from fastapi import APIRouter, HTTPException

from local_rag.document_admin.contracts import ActivateDocument, UploadDocument
from local_rag.document_admin.service import AdminError, DocumentAdmin
from local_rag.core.observability import exception


def install_admin(app, root, *, service=None):
    router = APIRouter(prefix='/admin', tags=['Documenti — Admin prototipo'])
    creation_lock = threading.Lock()
    app.state.document_admin = service

    def manager():
        with creation_lock:
            if app.state.document_admin is None:
                app.state.document_admin = DocumentAdmin(root)
        return app.state.document_admin

    def call(function):
        try:
            return function()
        except AdminError as exc:
            exception("admin.request_rejected", exc, code=exc.code, status_code=exc.status)
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=exc.status,
                                content={'prototype': True, 'status': 'error', 'code': exc.code, 'message': str(exc)})
        except (ValueError, OSError) as exc:
            exception("admin.request_failed", exc, code="document_processing_error", status_code=409)
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=409, content={'prototype': True, 'status': 'error',
                                'code': 'document_processing_error', 'message': str(exc)})

    @router.get('/documents')
    def documents():
        return call(lambda: manager().documents())

    @router.post('/documents')
    def upload(request: UploadDocument):
        return call(lambda: manager().upload(request))

    @router.get('/jobs')
    def jobs():
        return call(lambda: manager().list_jobs())

    @router.get('/jobs/{job_id}')
    def job(job_id: str):
        return call(lambda: manager().job(job_id))

    @router.post('/jobs/{job_id}/retry')
    def retry(job_id: str):
        return call(lambda: manager().retry(job_id))

    @router.post('/jobs/{job_id}/activate')
    def activate(job_id: str, request: ActivateDocument):
        def execute():
            # Serialize corpus publication with this backend's graph decisions.
            # Pending proposals remain persisted and fail their existing evidence
            # fingerprint check if the source generation has changed.
            with app.state.agent._exclusive():
                return manager().activate(job_id, acknowledge_warnings=request.acknowledge_warnings)
        return call(execute)

    app.include_router(router)
