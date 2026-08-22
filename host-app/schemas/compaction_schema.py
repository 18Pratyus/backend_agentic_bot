from pydantic import BaseModel


class ContextUsageOut(BaseModel):
    context_token_count: int
    usage_percent: float
    needs_compaction: bool


class RunCompactionRequest(BaseModel):
    strategy: str
    trigger_type: str = "manual"


class RunCompactionResponse(BaseModel):
    compaction_event_id: str
    tokens_before: int
    tokens_after: int
