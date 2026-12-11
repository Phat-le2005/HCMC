"""
ATSME v8.1 — Tri-Modal Swarm Architecture: Databases (Production)
=====================================================================
Load dữ liệu THẬT từ D:\\HCMC\\Dataa\\artifacts:
  - TemporalDB: Load toàn bộ keyframe_btc_map.parquet → mapping frame_id ↔ video_id/timestamp/image_path
  - VisualDB: FAISS index cho CLIP features (mock khi chưa có)
  - AsrDB: FAISS + DuckDB cho lời thoại
  - OcrTemporalDB: FAISS + DuckDB cho chữ viết
"""
import glob
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import duckdb
import faiss
import numpy as np
import pandas as pd

from config import (
    ASR_CORPUS_PATH,
    ASR_FAISS_PATH,
    CLIP_EMBEDDING_DIM,
    KEYFRAME_MAP_DIR,
    OCR_CORPUS_PATH,
    OCR_FAISS_PATH,
    OCR_TRACKS_PATH,
    VISUAL_FAISS_PATH,
)

logger = logging.getLogger("atsme.database")


# =====================================================================
# TEMPORAL DB — Load từ keyframe_btc_map.parquet THẬT
# =====================================================================

class TemporalDB:
    """
    Quản lý mapping: global_id → (video_id, timestamp, image_path).
    Load từ tất cả file keyframe_btc_map.parquet trong keyframe_btc_full/.
    """
    def __init__(self):
        self.df: pd.DataFrame = None
        self._id_to_row: Dict[int, dict] = {}
        self._frame_to_video: Dict[str, str] = {}
        self._frame_to_ts: Dict[str, float] = {}
        self._frame_to_img: Dict[str, str] = {}
        self._frame_to_frame_idx: Dict[str, int] = {}
        self._video_to_frames: Dict[str, List[Tuple[float, str]]] = {}
        self._loaded = False
        self.total_entries = 0

    def load(self):
        global_map_path = KEYFRAME_MAP_DIR / "indexes" / "keyframe_btc_global_map.parquet"
        
        if global_map_path.exists():
            try:
                self.df = pd.read_parquet(global_map_path)
                self.total_entries = len(self.df)
                
                # Build lookup dictionaries
                for idx, row in self.df.iterrows():
                    # Lấy global_v2_id làm index chính xác ánh xạ với FAISS
                    gid = int(row["global_v2_id"])
                    vid = str(row["video_id"])
                    # Trong global map, timestamp tên là timestamp_sec
                    ts = float(row.get("timestamp_sec", 0))
                    
                    kf_idx = int(row["keyframe_v2_idx"])
                    frame_id = f"{vid}_{kf_idx}"
                    
                    kaggle_path = str(row.get("image_path", ""))
                    parts = kaggle_path.split("/keyframes/")
                    if len(parts) >= 2:
                        local_rel = parts[-1]
                    else:
                        local_rel = f"{vid}/{row.get('keyframe_name', f'{kf_idx:03d}.jpg')}"
                    
                    f_idx = int(row.get("frame_idx", row.get("keyframe_v2_idx", 0)))
                    self._frame_to_video[frame_id] = vid
                    self._frame_to_ts[frame_id] = ts
                    self._frame_to_img[frame_id] = local_rel
                    self._frame_to_frame_idx[frame_id] = f_idx
                    self._video_to_frames.setdefault(vid, []).append((ts, frame_id))
                    
                    self._id_to_row[gid] = {"video_id": vid, "timestamp": ts, "image_path": local_rel, "frame_id": frame_id, "frame_idx": f_idx}
                
                logger.info(f"[TemporalDB] Loaded {self.total_entries} keyframes từ global_map")
            except Exception as e:
                logger.error(f"[TemporalDB] Không đọc được {global_map_path}: {e}")
        else:
            logger.warning(f"[TemporalDB] Không tìm thấy file {global_map_path}")
            
        self._loaded = True

    def get_video_id(self, frame_id: str) -> str:
        return self._frame_to_video.get(frame_id, frame_id.split("_")[0] if "_" in frame_id else "unknown")
    
    def get_timestamp(self, frame_id: str) -> float:
        return self._frame_to_ts.get(frame_id, 0.0)
    
    def get_image_path(self, frame_id: str) -> str:
        """Trả về đường dẫn tương đối: L21_V001/001.jpg"""
        return self._frame_to_img.get(frame_id, "")

    def get_frame_idx(self, frame_id: str) -> int:
        """Trả về BTC Index frame thật để nộp bài (ví dụ 921 thay vì 8)."""
        if frame_id in self._frame_to_frame_idx:
            return self._frame_to_frame_idx[frame_id]
        if "_" in frame_id:
            try:
                parts = frame_id.split("_")
                return int(parts[-1])
            except Exception:
                return 0
        return 0

    def get_closest_frame_id(self, video_id: str, target_ts: float) -> str:
        """Tìm frame_id có timestamp gần target_ts nhất trong video."""
        frames = self._video_to_frames.get(video_id)
        if not frames:
            return ""
        return min(frames, key=lambda item: abs(item[0] - target_ts))[1]
    
    def get_all_frame_ids(self) -> List[str]:
        return list(self._frame_to_video.keys())
    
    def get_frame_ids_for_video(self, video_id: str) -> List[str]:
        return [fid for _, fid in self._video_to_frames.get(video_id, [])]

    def get_frame_id_by_global(self, global_id: int) -> str:
        row = self._id_to_row.get(global_id)
        if row:
            return row["frame_id"]
        return ""



# =====================================================================
# SYMBOLIC DB (Object Detection — Mock)
# =====================================================================

class SymbolicDB:
    def __init__(self):
        self._loaded = False

    def load(self):
        self._loaded = True

    def has_entity(self, frame_id: str, entity: str) -> bool:
        return True


# =====================================================================
# VISUAL DB
# =====================================================================

class VisualDB:
    """FAISS index cho CLIP features"""
    def __init__(self):
        self._dim = CLIP_EMBEDDING_DIM
        self.index = faiss.IndexFlatIP(self._dim)
        self.frame_ids: List[str] = []
        self._loaded = False
        self.total_vectors = 0

    def load(self, temporal_db: TemporalDB = None):
        """Load CLIP FAISS thật. Nếu chưa có file thật, báo lỗi."""
        self.temporal_db = temporal_db
        if VISUAL_FAISS_PATH.exists():
            self.index = faiss.read_index(str(VISUAL_FAISS_PATH))
            self.total_vectors = self.index.ntotal
            logger.info(f"[VisualDB] ✅ Loaded FAISS CLIP THẬT: {self.total_vectors} vectors (dim={self.index.d})")
        else:
            self.total_vectors = 0
            logger.error(f"[VisualDB] ❌ KHÔNG TÌM THẤY file FAISS thật: {VISUAL_FAISS_PATH}")
        self._loaded = True

    def search(self, query_vector: np.ndarray, top_k: int = 500) -> List[Tuple[str, float]]:
        if not self._loaded or not self.index or self.index.ntotal == 0:
            return []
        actual_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, actual_k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0:
                # Map FAISS index (chính là global_id) sang frame_id
                frame_id = self.temporal_db.get_frame_id_by_global(int(idx)) if self.temporal_db else ""
                if frame_id:
                    results.append((frame_id, float(distances[0][i])))
        return results


# =====================================================================
# ASR DB (FAISS THẬT + DuckDB Zero-Copy)
# =====================================================================

class AsrDB:
    def __init__(self):
        self.index = None
        self._loaded = False
        self.corpus_path = str(ASR_CORPUS_PATH)
        self.corpus_df: Optional[pd.DataFrame] = None
        self.total_vectors = 0

    def load(self):
        if ASR_FAISS_PATH.exists() and ASR_CORPUS_PATH.exists():
            self.index = faiss.read_index(str(ASR_FAISS_PATH))
            self.total_vectors = self.index.ntotal
            try:
                self.corpus_df = pd.read_parquet(self.corpus_path)
            except Exception as e:
                logger.error(f"[AsrDB] Error reading corpus parquet: {e}")
                self.corpus_df = pd.DataFrame()
            logger.info(f"[AsrDB] ✅ Loaded FAISS: {self.total_vectors} vectors, Corpus: {len(self.corpus_df)} rows.")
        else:
            logger.warning(f"[AsrDB] ❌ File không tồn tại: {ASR_FAISS_PATH}")
            self.index = None
        self._loaded = True

    def search(self, query_vector: np.ndarray, top_k: int = 100) -> List[Dict]:
        if not self._loaded or not self.index or self.index.ntotal == 0 or self.corpus_df is None or self.corpus_df.empty:
            return []
        
        actual_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, actual_k)
        
        results = []
        n_rows = len(self.corpus_df)
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < n_rows:
                row = self.corpus_df.iloc[idx]
                results.append({
                    "video_id": str(row.get("video_id", "unknown")),
                    "text": str(row.get("text_clean", row.get("text", ""))),
                    "start": float(row.get("start", 0.0)),
                    "end": float(row.get("end", 0.0)),
                    "score": float(distances[0][i])
                })
        return results

    def search_exact(self, query: str) -> List[Dict]:
        if not self._loaded or self.corpus_df is None or self.corpus_df.empty:
            return []
        try:
            q_lower = query.lower()
            mask = (
                self.corpus_df["text_clean"].str.lower().str.contains(q_lower, regex=False, na=False) |
                self.corpus_df["text_raw"].str.lower().str.contains(q_lower, regex=False, na=False)
            )
            matched_df = self.corpus_df[mask].head(100)
            results = []
            for _, row in matched_df.iterrows():
                results.append({
                    "video_id": str(row.get("video_id", "unknown")),
                    "text": str(row.get("text_clean", row.get("text_raw", ""))),
                    "start": float(row.get("start", 0.0)),
                    "end": float(row.get("end", 0.0)),
                    "score": 1.0
                })
            return results
        except Exception as e:
            logger.error(f"[AsrDB] exact search error: {e}")
            return []

    def get_transcript_for_video(self, video_id: str) -> str:
        """Lấy toàn bộ transcript ASR theo thứ tự thời gian của video_id."""
        if not self._loaded or self.corpus_df is None or self.corpus_df.empty:
            return ""
        try:
            v_df = self.corpus_df[self.corpus_df["video_id"] == video_id].sort_values(by="start")
            if v_df.empty:
                return ""
            lines = []
            for _, r in v_df.iterrows():
                t = r.get("text_clean") or r.get("text_raw") or ""
                if t:
                    lines.append(f"[{r.get('start', 0.0):.1f}s - {r.get('end', 0.0):.1f}s]: {t}")
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[AsrDB] Error getting transcript for {video_id}: {e}")
            return ""


# =====================================================================
# OCR TEMPORAL DB (FAISS THẬT + In-Memory Fast Lookup)
# =====================================================================

class OcrTemporalDB:
    def __init__(self):
        self.index = None
        self._loaded = False
        self.corpus_path = str(OCR_CORPUS_PATH)
        self.tracks_path = str(OCR_TRACKS_PATH)
        self.corpus_df: Optional[pd.DataFrame] = None

    def load(self):
        if OCR_FAISS_PATH.exists():
            self.index = faiss.read_index(str(OCR_FAISS_PATH))
            try:
                if Path(self.corpus_path).exists():
                    self.corpus_df = pd.read_parquet(self.corpus_path)
            except Exception as e:
                logger.error(f"[OcrTemporalDB] Error reading OCR parquet: {e}")
            logger.info(f"[OcrTemporalDB] ✅ Loaded FAISS: {self.index.ntotal} vectors, Corpus: {len(self.corpus_df) if self.corpus_df is not None else 0} rows.")
        else:
            logger.warning(f"[OcrTemporalDB] ❌ File không tồn tại: {OCR_FAISS_PATH}")
            self.index = None
        self._loaded = True

    def search(self, query_vector: np.ndarray, top_k: int = 100) -> List[Dict]:
        if not self._loaded or not self.index or self.index.ntotal == 0 or self.corpus_df is None or self.corpus_df.empty:
            return []
        
        actual_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, actual_k)
        
        results = []
        n_rows = len(self.corpus_df)
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < n_rows:
                row = self.corpus_df.iloc[idx]
                results.append({
                    "video_id": str(row.get("video_id", "unknown")),
                    "text": str(row.get("consensus_text", row.get("text", ""))),
                    "timestamp": float(row.get("start_time", row.get("timestamp", 0.0))),
                    "score": float(distances[0][i])
                })
        return results

    def search_exact(self, query: str) -> List[Dict]:
        if not self._loaded or self.corpus_df is None or self.corpus_df.empty:
            return []
        try:
            q_lower = query.lower()
            text_col = "consensus_text" if "consensus_text" in self.corpus_df.columns else "text"
            mask = self.corpus_df[text_col].str.lower().str.contains(q_lower, regex=False, na=False)
            if "corrected_text" in self.corpus_df.columns:
                mask = mask | self.corpus_df["corrected_text"].str.lower().str.contains(q_lower, regex=False, na=False)
                
            matched_df = self.corpus_df[mask].head(100)
            results = []
            for _, row in matched_df.iterrows():
                results.append({
                    "video_id": str(row.get("video_id", "unknown")),
                    "text": str(row.get("consensus_text") or row.get("corrected_text", "")),
                    "timestamp": float(row.get("start_time", row.get("timestamp", 0.0))),
                    "score": 1.0
                })
            return results
        except Exception as e:
            logger.error(f"[OcrTemporalDB] exact search error: {e}")
            return []

    def get_ocr_for_video(self, video_id: str) -> str:
        """Lấy toàn bộ các đoạn OCR xuất hiện trên video theo thứ tự thời gian."""
        if not self._loaded or not Path(self.tracks_path).exists():
            return ""
        try:
            conn = duckdb.connect()
            df = conn.execute(
                """
                SELECT start_time, consensus_text, corrected_text
                FROM read_parquet(?)
                WHERE video_id = ?
                ORDER BY start_time ASC
                """,
                [self.tracks_path, video_id],
            ).df()
            conn.close()
            if df.empty:
                return ""
            seen = set()
            lines = []
            for _, r in df.iterrows():
                t = r.get("consensus_text") or r.get("corrected_text") or ""
                if t and t not in seen:
                    seen.add(t)
                    lines.append(f"[{r.get('start_time', 0.0):.1f}s]: {t}")
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[OcrTemporalDB] Error getting OCR for {video_id}: {e}")
            return ""



