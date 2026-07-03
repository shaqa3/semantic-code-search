"""Pydantic request/response schemas for the API."""

from typing import List, Optional

from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    path: str = Field(..., min_length=1, description="Absolute or ~ path to a repo directory.")
    name: Optional[str] = Field(None, description="Prefix stored paths with this repo name.")


class IndexResponse(BaseModel):
    name: str
    n_files: int
    n_chunks: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = None
    hybrid: bool = True


class ExplainRequest(BaseModel):
    chunk_id: int


class PRSummaryRequest(BaseModel):
    diff: str = Field(..., min_length=1)


class EvalRequest(BaseModel):
    hybrid: bool = True
    top_k: Optional[int] = None
