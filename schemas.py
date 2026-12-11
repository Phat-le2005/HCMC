"""
ATSME v8.0 — Tri-Modal Swarm Architecture: Pydantic Schemas
=====================================================================
Hỗ trợ dữ liệu Đa giác quan: Visual, ASR (Thính giác), OCR (Chữ viết)
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


# =====================================================================
# ENUMS
# =====================================================================

class QueryType(str, Enum):
    KIS = "KIS"
    QNA = "QnA"
    TRAKE = "TRAKE"


# =====================================================================
# REQUEST & RESPONSE MODELS (FASTAPI)
# =====================================================================

class QueryRequest(BaseModel):
    query_text: str = Field(..., min_length=1)
    top_k: int = Field(default=100, ge=1, le=500)
    query_type_hint: Optional[QueryType] = None


class FrameResult(BaseModel):
    frame_id: str
    video_id: str = ""
    timestamp: float = 0.0
    score: float = 0.0
    keyframe_path: str = ""


class EventCluster(BaseModel):
    video_id: str
    frames: List[FrameResult]
    cluster_score: float = 0.0
    time_range: str = ""


class BaseResponse(BaseModel):
    query_text: str
    query_type: QueryType
    pipeline_mode: str = "full"
    total_candidates: int = 0
    latency_ms: float = 0.0


class KISItem(BaseModel):
    video_id: str
    frame_id: str
    frame_idx: int = 0
    score: float = 0.0
    timestamp: float = 0.0
    image_url: str = ""


class KISResponse(BaseResponse):
    results: List[KISItem] = []


class QnAItem(BaseModel):
    video_id: str
    frame_id: str
    frame_idx: int = 0
    answer: str = ""
    score: float = 0.0
    timestamp: float = 0.0
    image_url: str = ""


class QnAResponse(BaseResponse):
    results: List[QnAItem] = []


class QnAskRequest(BaseModel):
    query_text: str
    video_id: str
    frame_id: Optional[str] = None


class QnAskResponse(BaseModel):
    video_id: str
    frame_id: str
    frame_idx: int = 0
    answer: str
    confidence: float = 0.95
    submission_line: str = ""
    latency_ms: float = 0.0



class TRAKEItem(BaseModel):
    video_id: str
    frame_ids: List[str] = []
    frame_indices: List[int] = []
    scores: List[float] = []
    time_range: str = ""
    alignment_score: float = 0.0
    image_url: str = ""
    image_urls: List[str] = []


class TRAKEResponse(BaseResponse):
    results: List[TRAKEItem] = []


SearchResponseUnion = Union[KISResponse, QnAResponse, TRAKEResponse]


# =====================================================================
# INTERNAL DATA MODELS (AGENTS FLOW)
# =====================================================================

class DynamicWeights(BaseModel):
    """Trọng số phân bổ cho 3 luồng giác quan."""
    visual: float = 0.5
    asr: float = 0.25
    ocr: float = 0.25


class ParsedQuery(BaseModel):
    """Kết quả phân tích từ Commander."""
    semantic_query: str = ""
    visual_queries: List[str] = []
    asr_query: str = ""
    ocr_query: str = ""
    entities: List[str] = []
    is_complex: bool = False
    raw_query: str = ""
    query_type: QueryType = QueryType.KIS
    sub_queries: List[str] = []
    dynamic_weights: DynamicWeights = Field(default_factory=DynamicWeights)
    detected_entities: List[str] = []
    ocr_exact_strings: List[str] = []


class ScoredFrame(BaseModel):
    """
    v8.0: Lưu trữ điểm số độc lập từ 3 luồng trước khi Fusion.
    """
    frame_id: str
    score_visual: float = 0.0
    score_asr: float = 0.0
    score_ocr: float = 0.0
    score_entity: float = 0.0
    
    total_score: float = 0.0  # Điểm sau khi dung hợp (Fusion Score)


class ASRMatch(BaseModel):
    """Nội dung lời thoại bắt được."""
    video_id: str
    text: str
    timestamp_start: float
    timestamp_end: float
    score: float = 0.0


class OCRTrack(BaseModel):
    """Nội dung chữ viết bắt được trên màn hình."""
    video_id: str
    text: str
    timestamp: float
    bbox: List[float] = []  # Tọa độ bounding box
    score: float = 0.0


class ObjectInfo(BaseModel):
    label: str
    confidence: float = 0.0
    bbox: List[float] = []


class VLMResult(BaseModel):
    frame_id: str
    vlm_score: float = 0.0
    vlm_reasoning: str = ""
    answer: str = ""


class DiversityRankedResult(BaseModel):
    ranked_frames: List[FrameResult] = []
    diversity_enforced_top_k: int = 5
    unique_videos_in_top: int = 0


class SequenceAlignmentResult(BaseModel):
    video_id: str
    aligned_frame_ids: List[str] = []
    aligned_timestamps: List[float] = []
    alignment_cost: float = 0.0
    alignment_score: float = 0.0
