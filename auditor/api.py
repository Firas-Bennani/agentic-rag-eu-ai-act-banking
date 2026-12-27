"""HTTP API.   uvicorn auditor.api:app"""

import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from auditor.config import settings
from auditor.schemas import Provision
from auditor.service import get_auditor
from auditor.workflow import Auditor


def check_key(x_api_key: Annotated[str, Header()] = "") -> None:
    if settings.api_key and not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "Invalid API key")


app = FastAPI(title="Bank AI Act Auditor")
guarded = [Depends(check_key)]
AuditorDep = Annotated[Auditor, Depends(get_auditor)]


class AuditRequest(BaseModel):
    description: str = Field(min_length=1, max_length=settings.max_description_chars)


class DecisionRequest(BaseModel):
    approved: bool
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field("", max_length=1000)


def view(auditor: Auditor, audit_id: str) -> dict:
    try:
        return {"id": audit_id, "status": auditor.status(audit_id), **auditor.state(audit_id)}
    except KeyError:
        raise HTTPException(404, "Audit not found") from None


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/audits", status_code=201, dependencies=guarded)
def create(body: AuditRequest, auditor: AuditorDep) -> dict:
    try:
        return view(auditor, auditor.start(body.description))
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/audits/{audit_id}", dependencies=guarded)
def read(audit_id: str, auditor: AuditorDep) -> dict:
    return view(auditor, audit_id)


@app.post("/audits/{audit_id}/decision", dependencies=guarded)
def decide(audit_id: str, body: DecisionRequest, auditor: AuditorDep) -> dict:
    view(auditor, audit_id)
    try:
        auditor.decide(audit_id, body.approved, body.reviewer, body.comment)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    return view(auditor, audit_id)


@app.get("/search", dependencies=guarded)
def search(q: Annotated[str, Query(min_length=2, max_length=500)], auditor: AuditorDep) -> list[Provision]:
    return auditor.retriever.hybrid(q)
