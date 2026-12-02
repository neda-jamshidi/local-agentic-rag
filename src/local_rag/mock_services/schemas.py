"""Validated operational contracts. Source identity and synthetic state stay separate."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Simulation(Contract):
    simulation: Literal[True]
    label: Literal["SIMULATED"]
    fixture_version: str = Field(min_length=1, max_length=100)
    observed_at: str = Field(min_length=1)

    @field_validator("simulation", mode="before")
    @classmethod
    def explicit_simulation(cls, value):
        if type(value) is not bool or value is not True:
            raise ValueError("Every operational record must explicitly carry simulation=true")
        return value


class SearchPartsArgs(Contract):
    query: str = Field(min_length=1, max_length=120)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("A nonempty search query is required")
        return value.strip()


class StockArgs(Contract):
    code: str = Field(min_length=1, max_length=64)

    @field_validator("code")
    @classmethod
    def normalize(cls, value):
        if not value.strip():
            raise ValueError("A part code is required")
        return value.strip().upper()


class AssetArgs(Contract):
    asset_id: str = Field(pattern=r"^SIM-ASSET-[A-Z0-9-]{1,40}$", max_length=64)


class WorkOrderArgs(Contract):
    work_order_id: str = Field(pattern=r"^SIM-WO-[A-Z0-9-]{1,64}$", max_length=80)


class IdentityProvenance(Contract):
    document_id: str
    version_id: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    page: int = Field(ge=1)
    table: str | None
    row_index: int | None
    block_id: str
    source_text: str


class CatalogPart(Contract):
    part_id: str = Field(min_length=1, max_length=64)
    warehouse_code: str | None = None
    manufacturer_code: str | None = None
    approved_product: str | None = None
    description: str = Field(min_length=1, max_length=500)
    mapping_status: Literal["mapped", "unmapped"]
    identity_provenance: list[IdentityProvenance] = Field(min_length=1)

    @model_validator(mode="after")
    def mapping_consistency(self):
        if self.mapping_status == "mapped" and (not self.warehouse_code or self.part_id != self.warehouse_code):
            raise ValueError("Mapped identities require their exact warehouse code")
        if self.mapping_status == "unmapped" and self.warehouse_code is not None:
            raise ValueError("Unmapped identities cannot invent a warehouse code")
        return self


class PartRecord(CatalogPart, Simulation):
    stock_quantity: int | None = Field(default=None, ge=0)
    stock_unit: str = "unit"
    warehouse_location: str | None = None
    revision: int = Field(ge=1)


class SearchPartsResult(Simulation):
    status: Literal["found", "no_matches"]
    query: str
    parts: list[PartRecord]

    @model_validator(mode="after")
    def found_matches(self):
        if (self.status == "found") != bool(self.parts):
            raise ValueError("Search status must agree with the returned records")
        if len({part.part_id for part in self.parts}) != len(self.parts):
            raise ValueError("Search results cannot duplicate part identities")
        return self


class StockResult(Simulation):
    status: Literal["in_stock", "out_of_stock", "unknown_part", "unknown_stock"]
    code: str
    part: PartRecord | None

    @model_validator(mode="after")
    def quantity_consistency(self):
        quantity = self.part.stock_quantity if self.part else None
        if self.status == "unknown_part" and self.part is not None:
            raise ValueError("Unknown parts cannot carry invented stock")
        if self.status != "unknown_part" and self.part is None:
            raise ValueError("Known stock states require a known part")
        if self.status == "out_of_stock" and quantity != 0:
            raise ValueError("Zero stock must be an observed synthetic zero")
        if self.status == "in_stock" and (quantity is None or quantity <= 0):
            raise ValueError("In-stock records require a positive synthetic quantity")
        if self.status == "unknown_stock" and quantity is not None:
            raise ValueError("Unknown stock must not become zero")
        return self


class AssetRecord(Simulation):
    asset_id: str
    name: str
    equipment: Literal["DEMO-MACHINE"]
    site_context: Literal["Area dimostrativa"]
    asset_mapping: Literal["synthetic fixture association; not a documented serial number"]
    revision: int = Field(ge=1)


class AssetResult(Simulation):
    status: Literal["found", "unknown_asset"]
    asset: AssetRecord | None

    @model_validator(mode="after")
    def found_matches(self):
        if (self.status == "found") != (self.asset is not None):
            raise ValueError("Asset status must agree with the returned record")
        return self


class WorkOrderPayload(Contract):
    asset_id: str = Field(pattern=r"^SIM-ASSET-[A-Z0-9-]{1,40}$", max_length=64)
    title: str = Field(min_length=1, max_length=160)
    user_report: str = Field(min_length=1, max_length=2000)
    warehouse_codes: list[str] = Field(default_factory=list, max_length=12)
    priority: Literal["low", "normal", "high"] = "normal"
    evidence_dependent: bool = False
    evidence_question: str | None = Field(default=None, max_length=1000)

    @field_validator("title", "user_report")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value.strip()

    @field_validator("warehouse_codes")
    @classmethod
    def canonical_codes(cls, values):
        import re
        normalized = [value.strip().upper() for value in values]
        if any(not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{1,63}", value) for value in normalized):
            raise ValueError("CMMS part references require valid warehouse identifiers")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate part codes are not permitted")
        return sorted(normalized)

    @model_validator(mode="after")
    def evidence_request(self):
        if self.evidence_dependent and not (self.evidence_question and self.evidence_question.strip()):
            raise ValueError("Evidence-dependent proposals require an explicit evidence question")
        return self


class EvidenceGate(Contract):
    allowed: bool
    basis: Literal["user_report", "document_evidence"]
    reasons: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    generation_id: str
    fingerprint: str
    limitations: list[str] = Field(default_factory=list)
    checks: list[dict[str, Any]] = Field(default_factory=list)
    part_identity_provenance: list[dict[str, Any]] = Field(default_factory=list)


class WorkOrderRecord(Simulation):
    work_order_id: str
    proposal_id: str | None
    status: Literal["draft"]
    payload: WorkOrderPayload
    description_source: Literal["user_report_not_verified_maintenance_advice"]
    created_at: str


class WorkOrdersResult(Simulation):
    status: Literal["found", "unknown_asset"]
    asset_id: str
    work_orders: list[WorkOrderRecord]

    @model_validator(mode="after")
    def asset_matches(self):
        if self.status == "unknown_asset" and self.work_orders:
            raise ValueError("Unknown assets cannot have invented work orders")
        if any(order.payload.asset_id != self.asset_id for order in self.work_orders):
            raise ValueError("Work-order records must belong to the requested asset")
        if len({order.work_order_id for order in self.work_orders}) != len(self.work_orders):
            raise ValueError("Work-order records cannot duplicate identities")
        return self


class WorkOrderResult(Simulation):
    status: Literal["found", "unknown_work_order"]
    work_order: WorkOrderRecord | None

    @model_validator(mode="after")
    def found_matches(self):
        if (self.status == "found") != (self.work_order is not None):
            raise ValueError("Work-order status must agree with the returned record")
        return self


class Proposal(Simulation):
    proposal_id: str
    session_id: str
    request_id: str
    tool: Literal["cmms.create_work_order"]
    payload: WorkOrderPayload
    payload_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    generation_id: str
    evidence_fingerprint: str
    evidence: EvidenceGate
    state_fingerprint: str
    effect: str
    status: Literal["pending", "approved", "rejected", "expired", "invalidated", "executed"]
    created_at: str
    expires_at: str
    decision: Literal["approve", "reject"] | None = None
    decision_at: str | None = None
    result: WorkOrderRecord | None = None


class DecisionArgs(Contract):
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    payload_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    decision: Literal["approve", "reject"]

