from __future__ import annotations

from typing import Literal, TypedDict
from pydantic import Field, field_validator, model_validator
from local_rag.mock_services.schemas import Contract, DecisionArgs, WorkOrderPayload


class ChatRequest(Contract):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")
    message: str = Field(min_length=1, max_length=2000)
    intent: Literal["auto", "document_qa", "inventory", "cmms_lookup", "cmms_proposal"] = "auto"
    part_query: str | None = Field(default=None, min_length=1, max_length=120)
    asset_id: str | None = Field(default=None, pattern=r"^SIM-ASSET-[A-Z0-9-]{1,40}$", max_length=64)
    work_order_id: str | None = Field(default=None, pattern=r"^SIM-WO-[A-Z0-9-]{1,64}$", max_length=80)
    work_order: WorkOrderPayload | None = None
    use_qwen: bool = False
    cache_only: bool = False

    @field_validator("message", "part_query")
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Text must not be blank")
        return value.strip() if value is not None else value

    @model_validator(mode="after")
    def coherent_request(self):
        if self.work_order and self.intent not in {"auto", "cmms_proposal"}:
            raise ValueError("Work-order payload requires the work-order proposal route")
        if self.work_order and self.asset_id and self.asset_id != self.work_order.asset_id:
            raise ValueError("Asset fields disagree")
        return self


DecisionRequest = DecisionArgs


class AgentState(TypedDict, total=False):
    session_id: str
    request_id: str
    request: dict
    message: str
    route: str
    status: str
    history: list[dict]
    context: dict
    clarification: dict | None
    proposal: dict | None
    action_status: str | None
    tool_result: dict | None
    answer: dict | None
    response: dict
    trace: list[str]
    error: dict | None
