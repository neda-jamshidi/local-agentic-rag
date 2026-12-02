from __future__ import annotations

import base64
from pathlib import PurePath
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class UploadDocument(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    filename: str = Field(min_length=1, max_length=180)
    content_base64: str = Field(min_length=1, max_length=4 * ((MAX_UPLOAD_BYTES + 2) // 3))
    title: str = Field(min_length=1, max_length=180)
    revision: str = Field(min_length=1, max_length=60)
    language: str = Field(pattern=r'^[a-z]{2,8}(?:-[A-Z]{2})?$')
    document_id: str | None = Field(default=None, pattern=r'^[A-Za-z0-9_-]{1,64}$')
    scope: str = Field(default='general', min_length=1, max_length=120)
    authority: Literal['unreviewed'] = 'unreviewed'

    @field_validator('filename')
    @classmethod
    def filename_valid(cls, value):
        if PurePath(value).name != value or '/' in value or '\\' in value or any(ord(c) < 32 for c in value):
            raise ValueError('Usa un nome file semplice, senza percorsi')
        if PurePath(value).suffix.lower() not in {'.pdf', '.docx'}:
            raise ValueError('Sono supportati solo PDF e DOCX')
        return value

    @field_validator('title', 'revision', 'scope')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Il campo non può essere vuoto')
        return value.strip()

    def decoded(self):
        try:
            content = base64.b64decode(self.content_base64, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError('Contenuto base64 non valido') from exc
        if not content or len(content) > MAX_UPLOAD_BYTES:
            raise ValueError('Il documento deve essere non vuoto e non superare 10 MiB')
        if self.filename.lower().endswith('.pdf') and not content.startswith(b'%PDF-'):
            raise ValueError('Il contenuto non è un PDF valido')
        if self.filename.lower().endswith('.docx') and not content.startswith(b'PK'):
            raise ValueError('Il contenuto non è un DOCX valido')
        return content


class ActivateDocument(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    acknowledge_warnings: bool
