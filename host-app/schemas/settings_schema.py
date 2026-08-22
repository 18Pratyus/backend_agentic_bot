from pydantic import BaseModel


class LlmProviderOut(BaseModel):
    provider: str


class SetLlmProviderRequest(BaseModel):
    provider: str
