"""
ATSME v8.0 — Module 2: Tri-Modal 6-Agent Swarm
=====================================================================
Hệ sinh thái Đa Đặc vụ 3 Giác quan:
  1. CommanderAgent: Phân luồng, cấp trọng số động (Visual/ASR/OCR)
  2. VisualSpatialAgent (Mắt): Khám phá không gian hình ảnh
  3. ASRAgent (Tai): Khám phá lời thoại
  4. OCRTemporalAgent (Đọc): Khám phá chữ viết & chuyển động chữ
  5. AlignmentAgent: Dung hợp điểm (Fusion Score), Diversity, DTW
  6. SupremeJudgeAgent: VLM/LLM phán quyết cuối cùng
=====================================================================
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    ASR_EMBEDDING_DIM,
    CLIP_EMBEDDING_DIM,
    DEFAULT_WEIGHT_ASR,
    DEFAULT_WEIGHT_OCR,
    DEFAULT_WEIGHT_VISUAL,
    KEYFRAMES_DIR,
    OCR_EMBEDDING_DIM,
    TEMPORAL_GAP_SECONDS,
    TOP_K_ASR,
    TOP_K_CLUSTERS,
    TOP_K_FINAL,
    TOP_K_OCR,
    TOP_K_SPATIAL,
)
from database import AsrDB, OcrTemporalDB, SymbolicDB, TemporalDB, VisualDB
from schemas import (
    ASRMatch,
    DiversityRankedResult,
    DynamicWeights,
    EventCluster,
    FrameResult,
    OCRTrack,
    ParsedQuery,
    QueryType,
    ScoredFrame,
    SequenceAlignmentResult,
    VLMResult,
)

logger = logging.getLogger("atsme.agents")


class BaseAgent(ABC):
    def __init__(self, name: str) -> None:
        self.name = name
        self.logger = logging.getLogger(f"atsme.agent.{name}")

    @abstractmethod
    def execute(self, *args, **kwargs):
        raise NotImplementedError


# =====================================================================
# AI Text Embedding Engine (Real Models)
# =====================================================================
def refine_visual_prompt(text: str) -> str:
    import os
    import re
    import logging
    import config
    from deep_translator import GoogleTranslator
    logger = logging.getLogger("atsme.prompt_refiner")
    
    prompt = (
        "Bạn là một chuyên gia mô tả hình ảnh cho AI thị giác (CLIP). Nhiệm vụ của bạn là nhận một câu mô tả hành động "
        "theo thời gian (tiếng Việt), và dịch nó sang một câu mô tả không gian tĩnh, thuần túy bằng tiếng Anh. "
        "CẤM dùng các từ chỉ thời gian (first moment, after, then). "
        f"Câu gốc: '{text}'\n"
        "Chỉ trả về duy nhất câu tiếng Anh, không giải thích."
    )
    # Lớp 1: Fallback Bằng Regex
    cleaned_text = re.sub(r'(?i)\b(khoảnh khắc đầu tiên|khoảng khắc đầu tiên|khoảnh khắc|khoảng khắc|đầu tiên|cuối cùng|bắt đầu|thấy|lúc|ngay khi|sau khi)\b', '', text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    if not cleaned_text:
        cleaned_text = text # Nếu cắt hết chữ thì dùng lại gốc
        
    try:
        translated_text = GoogleTranslator(source='vi', target='en').translate(cleaned_text)
        logger.info(f"[PromptRefiner] Regex+Translate: '{text}' -> '{translated_text}'")
        return translated_text
    except Exception as e:
        logger.warning(f"[PromptRefiner] Dịch lỗi: {e}. Dùng gốc.")
        return text

class TextEmbeddingEngine:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TextEmbeddingEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
        
    def __init__(self):
        if self._initialized: return
        self.logger = logging.getLogger("atsme.embeddings")
        try:
            from sentence_transformers import SentenceTransformer
            import open_clip
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.logger.info(f"Đang tải Text Embedding Models lên {self.device.upper()} (Có thể tốn vài phút lần đầu)...")
            
            # Mô hình 512d cho Hình ảnh (CLIP) - Dùng đúng open_clip để khớp 100% với FAISS
            self.clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
            self.clip_model.to(self.device)
            self.clip_model.eval()
            self.clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
            
            # Mô hình 384d cho Chữ/Lời thoại (E5)
            self.e5_model = SentenceTransformer("intfloat/multilingual-e5-small", device=self.device)
            
            self._initialized = True
            self.logger.info("✅ Load xong 2 AI Models (OpenCLIP ViT-B-32 & E5 384d)!")
        except Exception as e:
            self.logger.error(f"Lỗi khởi tạo mô hình nhúng: {e}")
            self._initialized = False

    def encode_clip(self, text: str) -> np.ndarray:
        if not self._initialized:
            raise RuntimeError("TextEmbeddingEngine chưa được khởi tạo.")
            
        # Tinh chỉnh prompt qua VLM hoặc dịch thuật
        translated_text = refine_visual_prompt(text)
            
        import torch
        tokens = self.clip_tokenizer([translated_text]).to(self.device)
        with torch.no_grad():
            vec = self.clip_model.encode_text(tokens)
            vec /= vec.norm(dim=-1, keepdim=True)
            
        return vec.cpu().numpy().astype(np.float32)
        
    def encode_e5(self, text: str) -> np.ndarray:
        if not self._initialized:
            raise RuntimeError("TextEmbeddingEngine chưa được khởi tạo.")
        # E5 model yêu cầu tiền tố "query: " cho đầu vào tìm kiếm
        vec = self.e5_model.encode([f"query: {text}"], convert_to_numpy=True).astype(np.float32)
        import faiss
        faiss.normalize_L2(vec)
        return vec

# Khởi tạo Singleton
engine = TextEmbeddingEngine()


def real_vlm_vqa(image_path: str, context_text: str, question: str) -> Dict:
    import os
    import config
    prompt = f"Ngữ cảnh OCR/ASR từ video: {context_text}\n\nCâu hỏi: {question}\n\nHãy trả lời trực tiếp, rất ngắn gọn, không giải thích dài dòng (tối đa 100 ký tự). Nếu ngữ cảnh không có thông tin, hãy dự đoán ngắn gọn nhất có thể."
    
    last_error = ""

    # 1. Ưu tiên Google Gemini Flash-Lite (Tốc độ siêu nhanh ~200ms, Quota 1,500 RPD)
    gemini_key = os.getenv("GEMINI_API_KEY") or getattr(config, "VLM_API_KEY", "")
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            for m_name in ['gemini-flash-lite-latest', 'gemini-2.0-flash', 'gemini-1.5-flash']:
                try:
                    model = genai.GenerativeModel(m_name)
                    response = model.generate_content(prompt)
                    ans = response.text.strip()
                    if ans:
                        return {"answer": ans[:150], "confidence": 0.95}
                except Exception:
                    continue
        except Exception as e:
            last_error = f"Gemini Error: {str(e)}"

    # 2. Fallback sang Groq/OpenAI
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    
    openai_key = os.getenv("OPENAI_API_KEY") or getattr(config, "LLM_API_KEY", "")
    openai_base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or getattr(config, "LLM_BASE_URL", "")
    llm_model = os.getenv("LLM_MODEL") or getattr(config, "LLM_MODEL", "gpt-4o-mini")
    
    if openai_key and (openai_base_url or openai_key.startswith("sk-") or openai_key.startswith("gsk_")):
        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=openai_key,
                base_url=openai_base_url if openai_base_url else None
            )
            response = client.chat.completions.create(
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100
            )
            ans = response.choices[0].message.content.strip()
            return {"answer": ans[:150], "confidence": 0.95}
        except Exception as e:
            last_error = f"OpenAI/Groq Error: {str(e)}"

    error_msg = last_error if last_error else "Vui lòng cấu hình OPENAI_API_KEY hoặc GEMINI_API_KEY"
    return {
        "answer": f"Lỗi VLM: {error_msg}"[:100],
        "confidence": 0.5
    }


def call_vlm_multi_images(image_paths: List[Path | str], prompt: str) -> str:
    """Quét trực quan nhiều keyframe của video bằng Gemini Flash-Lite."""
    import os
    import config
    from PIL import Image
    
    gemini_key = os.getenv("GEMINI_API_KEY") or getattr(config, "VLM_API_KEY", "")
    if not gemini_key:
        return ""
        
    try:
        import google.generativeai as genai
        genai.configure(api_key=gemini_key)
        model = genai.GenerativeModel("gemini-flash-lite-latest")
        
        contents = [prompt]
        loaded_count = 0
        for p in image_paths:
            path_obj = Path(p)
            if path_obj.exists():
                try:
                    img = Image.open(path_obj)
                    contents.append(img)
                    loaded_count += 1
                except Exception:
                    pass
                    
        if loaded_count == 0:
            return ""
            
        response = model.generate_content(contents)
        return response.text.strip() if response and response.text else ""
    except Exception as e:
        logger.error(f"[VLM Multi-Images Error] {e}")
        return ""



def mock_vlm_refine_keyframe(image_paths: List[str], sub_queries: List[str]) -> List[Dict]:
    results = []
    for img, sq in zip(image_paths, sub_queries):
        fid = Path(img).stem
        results.append({
            "original_frame_id": fid,
            "refined_frame_id": fid,
            "shift": 0,
            "confidence": 0.9
        })
    return results



class CommanderAgent(BaseAgent):
    """
    Phân loại KIS/QnA/TRAKE và cấp Dynamic Weights cho 3 luồng giác quan.
    """
    def __init__(self) -> None:
        super().__init__("Commander")

    def execute(self, query: str, type_hint: Optional[str] = None) -> ParsedQuery:
        self.logger.info(f"[Commander] Phân tích: '{query}'")
        
        query_lower = query.lower()
        
        # 1. Type Hint (User Override)
        q_type = QueryType.KIS
        if type_hint and type_hint in ("KIS", "QnA", "TRAKE"):
            q_type = QueryType(type_hint)
        else:
            is_qna = any(w in query_lower for w in ["?", "hỏi ", "là gì", "tên gì", "bao nhiêu", "ai", "thế nào"])
            is_trake = bool(re.search(r'\be[1-9][:.]|khoảnh khắc|sự kiện', query_lower)) or any(w in query_lower for w in ["then", "after", "next", "sequence"])
            if is_trake: q_type = QueryType.TRAKE
            elif is_qna: q_type = QueryType.QNA

        # 2. Dynamic Weighting Heuristics
        asr_keywords = ["nói", "says", "talking", "sound", "nghe", "voice", "audio"]
        # Loại trừ "chữ nhật" khỏi từ khóa OCR
        cleaned_for_kw = re.sub(r'(?i)\bhình\s+chữ\s+nhật\b|\bchữ\s+nhật\b', '', query_lower)
        ocr_keywords = ["chữ", "text", "dòng chữ", "biển báo", "word", "written", "sign", "áo có chữ", "áo in"]
        
        w_v, w_a, w_o = 1.0, 0.0, 0.0  # Mặc định ưu tiên Visual
        
        has_asr = any(re.search(rf'(?i)\b{k}\b', query_lower) for k in asr_keywords)
        has_ocr = any(re.search(rf'(?i)\b{k}\b', cleaned_for_kw) for k in ocr_keywords)
        
        if has_asr and has_ocr:
            w_v, w_a, w_o = 0.5, 0.25, 0.25
        elif has_asr:
            w_v, w_a, w_o = 0.6, 0.4, 0.0
        elif has_ocr:
            w_v, w_a, w_o = 0.6, 0.0, 0.4
            
        asr_query = ""
        ocr_query = ""
        
        def extract_after_keywords(text: str, kws: List[str]) -> str:
            for k in kws:
                if k in text.lower():
                    # Lấy đoạn sau keyword
                    match = re.split(rf'(?i)\b{k}\b', text, maxsplit=1)
                    if match and len(match) > 1:
                        return match[1].strip()
            return text
            
        if w_a > 0:
            asr_query = extract_after_keywords(query, asr_keywords)
        if w_o > 0:
            ocr_query = extract_after_keywords(query, ocr_keywords)
            
        blacklist = [
            "đoạn clip cần tìm là cảnh", "đoạn video mô tả cảnh", "đoạn clip cần tìm là",
            "đoạn clip bắt đầu với cảnh", "đoạn clip bắt đầu với", "tìm chính xác đoạn clip ngắn có",
            "đoạn video về tường thuật", "tìm chính xác phân cảnh", "tìm phân cảnh", "đoạn video mô tả",
            "trong khung hình gồm có", "nổi bật ở cận cảnh là", "đây là phần giới thiệu",
            "đoạn clip cần tìm", "đoạn video về", "đoạn clip về", "đoạn clip là cảnh",
            "khoảnh khắc", "đầu tiên", "cuối cùng", "bên trái", "bên phải", "phía trên", "phía dưới", "ở giữa"
        ]
        
        # Làm sạch câu truy vấn trước
        cleaned_query = query
        for bw in blacklist:
            cleaned_query = re.sub(rf'(?i)\b{bw}\b', '', cleaned_query)
        cleaned_query = re.sub(r'\s+', ' ', cleaned_query).strip()

        # 3. KIS Chunking: CHỈ cắt bằng dấu chấm hoặc xuống dòng để BẢO TOÀN NGỮ CẢNH
        parts = re.split(r'[.\n]', cleaned_query)
        visual_queries = []
        for p in parts:
            p_clean = p.strip()
            if len(p_clean.split()) >= 3:
                visual_queries.append(p_clean)
                
        if not visual_queries:
            visual_queries = [cleaned_query if cleaned_query else query]
            
        # 4. TRAKE Chunking: Cắt bằng các từ chuyển cảnh thời gian
        sub_queries = []
        if q_type == QueryType.TRAKE:
            trake_parts = re.split(r'(?i)\be[1-9][:.]', query)
            if len(trake_parts) > 1:
                sub_queries = [p.strip() for p in trake_parts[1:] if len(p.strip()) > 3]
            else:
                # Nếu không có tag, cắt bằng từ khóa thời gian tiếng Việt
                trake_parts = re.split(r'(?i)tiếp theo|sau đó|bước đầu tiên|phân cảnh cuối cùng|kết thúc|\n|\.', cleaned_query)
                sub_queries = [p.strip() for p in trake_parts if len(p.strip()) > 3]

        if q_type == QueryType.QNA:
            w_v, w_a, w_o = 0.4, 0.3, 0.3
            if not asr_query:
                asr_query = cleaned_query
            if not ocr_query:
                ocr_query = cleaned_query

        detected_entities = []
        acronyms = re.findall(r'\b[A-Z]{3,}\b', query)
        for a in acronyms:
            if a not in detected_entities:
                detected_entities.append(a)
        quotes = re.findall(r'[“"”\']([^“"”\']{2,})[“"”\']', query)
        for q in quotes:
            if q not in detected_entities:
                detected_entities.append(q.strip())

        weights = DynamicWeights(visual=w_v, asr=w_a, ocr=w_o)
        self.logger.info(f"[Commander] Type={q_type.value}, Weights=(V:{w_v:.1f}, A:{w_a:.1f}, O:{w_o:.1f})")
        self.logger.info(f"[Commander] Disentangled -> V: {visual_queries} | A: '{asr_query}' | O: '{ocr_query}'")
        
        return ParsedQuery(
            semantic_query=query,
            visual_queries=visual_queries,
            asr_query=asr_query,
            ocr_query=ocr_query,
            query_type=q_type,
            sub_queries=sub_queries,
            dynamic_weights=weights,
            detected_entities=detected_entities
        )


# =====================================================================
# Agent 2: VisualSpatialAgent
# =====================================================================

class VisualSpatialAgent(BaseAgent):
    def __init__(self, visual_db: VisualDB) -> None:
        super().__init__("Visual")
        self.visual_db = visual_db

    def execute(self, visual_queries: List[str], top_k: int = TOP_K_SPATIAL) -> List[ScoredFrame]:
        if self.visual_db.total_vectors == 0 or not visual_queries:
            return []
            
        self.logger.info(f"[Visual] FAISS MIN Search cho {len(visual_queries)} sub-queries")
        
        # 1. Mã hóa từng vector và tìm kiếm diện rộng
        import collections
        frame_scores = collections.defaultdict(dict)
        search_top_k = top_k * 5  # Tìm kiếm diện rộng để tăng khả năng giao thoa
        
        min_base_scores = []
        for i, q in enumerate(visual_queries):
            vec = engine.encode_clip(q)
            results = self.visual_db.search(vec, search_top_k)
            
            # Ghi nhận điểm cho các frame xuất hiện
            for fid, score in results:
                frame_scores[fid][i] = score
                
            # Tính base score cho vector này (dành cho frame bị thiếu)
            # Lấy điểm thấp nhất trong top 500 trừ đi 0.05 làm hình phạt
            if results:
                min_base_scores.append(results[-1][1] - 0.05)
            else:
                min_base_scores.append(0.0)
                
        N = len(visual_queries)
        import math
        # Adaptive Threshold: Nếu câu siêu dài (N >= 6), nới lỏng yêu cầu xuống 50%
        if N >= 6:
            K = math.ceil(0.5 * N)
        else:
            K = math.ceil(0.75 * N)
        final_results = []
        
        self.logger.info(f"[Visual] Soft-MIN Adaptive: N={N}, K={K}")
        
        # 2. Thuật toán Soft-MIN (Top-P Mean)
        for fid, scores_dict in frame_scores.items():
            # Lấp đầy điểm bị thiếu bằng min_base_scores tương ứng
            padded_scores = []
            for i in range(N):
                if i in scores_dict:
                    padded_scores.append(scores_dict[i])
                else:
                    padded_scores.append(min_base_scores[i])
            
            # Sắp xếp giảm dần và lấy Top K
            padded_scores.sort(reverse=True)
            top_k_scores = padded_scores[:K]
            
            # Tính trung bình điểm
            soft_min_score = sum(top_k_scores) / K
            
            final_results.append(ScoredFrame(frame_id=fid, score_visual=soft_min_score))
            
        # 3. Lọc Top K
        final_results.sort(key=lambda x: x.score_visual, reverse=True)
        return final_results[:top_k]


# =====================================================================
# Agent 3: ASRAgent (Tai)
# =====================================================================

class ASRAgent(BaseAgent):
    def __init__(self, asr_db: AsrDB) -> None:
        super().__init__("ASR")
        self.asr_db = asr_db

    def execute(self, semantic_query: str, top_k: int = TOP_K_ASR, exact_strings: Optional[List[str]] = None) -> List[ASRMatch]:
        if not self.asr_db._loaded or self.asr_db.total_vectors == 0:
            return []
            
        self.logger.info(f"[ASR] Nghe lời thoại cho '{semantic_query}' (exact_strings={exact_strings})")
        results = []
        if semantic_query:
            query_vector = engine.encode_e5(semantic_query)
            results = self.asr_db.search(query_vector, top_k)
            
        exact_results = []
        if exact_strings:
            for es in exact_strings:
                if len(es.strip()) >= 2:
                    exact_results.extend(self.asr_db.search_exact(es.strip()))
                    
        combined = exact_results + results
        seen = set()
        matches = []
        for r in combined:
            uid = f"{r['video_id']}_{r['start']:.1f}"
            if uid not in seen:
                seen.add(uid)
                matches.append(ASRMatch(
                    video_id=r["video_id"],
                    text=r["text"],
                    timestamp_start=r["start"],
                    timestamp_end=r["end"],
                    score=r["score"]
                ))
        matches.sort(key=lambda x: x.score, reverse=True)
        return matches[:top_k]


# =====================================================================
# Agent 4: OCRTemporalAgent (Chữ viết)
# =====================================================================

class OCRTemporalAgent(BaseAgent):
    def __init__(self, ocr_db: OcrTemporalDB) -> None:
        super().__init__("OCR")
        self.ocr_db = ocr_db

    def execute(self, semantic_query: str, top_k: int = TOP_K_OCR, exact_strings: Optional[List[str]] = None) -> List[OCRTrack]:
        if not self.ocr_db._loaded or not self.ocr_db.index:
            return []
            
        self.logger.info(f"[OCR] Đọc chữ cho '{semantic_query}' (exact_strings={exact_strings})")
        results = []
        if semantic_query:
            query_vector = engine.encode_e5(semantic_query)
            results = self.ocr_db.search(query_vector, top_k)
        
        exact_results = []
        if semantic_query:
            exact_results.extend(self.ocr_db.search_exact(semantic_query))
        if exact_strings:
            for es in exact_strings:
                if len(es.strip()) >= 2 and es.strip().lower() != semantic_query.lower():
                    exact_results.extend(self.ocr_db.search_exact(es.strip()))
        
        combined_results = exact_results + results
        seen = set()
        tracks = []
        for r in combined_results:
            uid = f"{r['video_id']}_{r['timestamp']:.1f}"
            if uid not in seen:
                seen.add(uid)
                tracks.append(OCRTrack(
                    video_id=r["video_id"],
                    text=r["text"],
                    timestamp=r["timestamp"],
                    score=r["score"]
                ))
        
        tracks.sort(key=lambda x: x.score, reverse=True)
        return tracks[:top_k]


# =====================================================================
# Agent 5: AlignmentAgent (Dung hợp)
# =====================================================================

class AlignmentAgent(BaseAgent):
    def __init__(self, temporal_db: TemporalDB) -> None:
        super().__init__("Alignment")
        self.temporal_db = temporal_db

    def execute(self, *args, **kwargs):
        pass

    def fuse_scores(
        self,
        visual_frames: List[ScoredFrame],
        asr_matches: List[ASRMatch],
        ocr_tracks: List[OCRTrack],
        weights: DynamicWeights
    ) -> List[ScoredFrame]:
        """
        Dung hợp điểm số 3 luồng sử dụng Hybrid Fusion (Base + Multiplicative Boosting).
        S_base = w_v * S_v + w_a * S_a + w_o * S_o
        Total_Score = S_base * (1 + w_a * S_a) * (1 + w_o * S_o)
        """
        self.logger.info(f"[Alignment] Hybrid Fusion: V({weights.visual}) + A({weights.asr}) + O({weights.ocr})")
        
        # Hàm Min-Max Normalization
        def min_max_norm(scores_dict):
            if not scores_dict: return {}
            vals = list(scores_dict.values())
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return {k: 1.0 for k in scores_dict}
            return {k: (v - min_v) / (max_v - min_v) for k, v in scores_dict.items()}
            
        # 1. Trích xuất và chuẩn hóa Visual Scores
        raw_v = {f.frame_id: f.score_visual for f in visual_frames}
        norm_v = min_max_norm(raw_v)
        
        # 2. Trích xuất ASR Scores (Mapping qua video_id với Timestamp)
        raw_a = {}
        if weights.asr > 0 and asr_matches:
            # Lưu trữ list tuples (timestamp, score)
            from collections import defaultdict
            vid_asr = defaultdict(list)
            for m in asr_matches:
                vid_asr[m.video_id].append((m.timestamp_start, m.score))
            raw_a = dict(vid_asr)
        # norm_a_vid cũ không còn phù hợp, ta sẽ tính max_score_vid để normalize
        max_a_score = max([s for lst in raw_a.values() for _, s in lst]) if raw_a else 1.0
        min_a_score = min([s for lst in raw_a.values() for _, s in lst]) if raw_a else 0.0
        range_a = max_a_score - min_a_score if max_a_score > min_a_score else 1.0
        
        # 3. Trích xuất OCR Scores (Mapping qua video_id với Timestamp)
        raw_o = {}
        if weights.ocr > 0 and ocr_tracks:
            from collections import defaultdict
            vid_ocr = defaultdict(list)
            for t in ocr_tracks:
                vid_ocr[t.video_id].append((t.timestamp, t.score))
            raw_o = dict(vid_ocr)
        max_o_score = max([s for lst in raw_o.values() for _, s in lst]) if raw_o else 1.0
        min_o_score = min([s for lst in raw_o.values() for _, s in lst]) if raw_o else 0.0
        range_o = max_o_score - min_o_score if max_o_score > min_o_score else 1.0
        
        # 4. Áp dụng Hybrid Fusion Formula
        candidate_frames = list(visual_frames)
        if not candidate_frames:
            seen_fids = set()
            for m in asr_matches:
                fid = self.temporal_db.get_closest_frame_id(m.video_id, m.timestamp_start)
                if fid and fid not in seen_fids:
                    seen_fids.add(fid)
                    candidate_frames.append(ScoredFrame(frame_id=fid, score_visual=0.0))
            for t in ocr_tracks:
                fid = self.temporal_db.get_closest_frame_id(t.video_id, t.timestamp)
                if fid and fid not in seen_fids:
                    seen_fids.add(fid)
                    candidate_frames.append(ScoredFrame(frame_id=fid, score_visual=0.0))

        result = []
        for f in candidate_frames:
            fid = f.frame_id
            vid = self.temporal_db.get_video_id(fid)
            f_ts = self.temporal_db.get_timestamp(fid)
            
            s_v = norm_v.get(fid, 0.0)
            
            # Cửa sổ thời gian (Temporal Window)
            # ASR: +- 5 giây
            s_a = 0.0
            if vid in raw_a:
                valid_a = [s for ts, s in raw_a[vid] if abs(f_ts - ts) <= 5.0]
                if valid_a:
                    max_raw = max(valid_a)
                    s_a = (max_raw - min_a_score) / range_a
                    
            # OCR: +- 2 giây
            s_o = 0.0
            if vid in raw_o:
                valid_o = [s for ts, s in raw_o[vid] if abs(f_ts - ts) <= 2.0]
                if valid_o:
                    max_raw = max(valid_o)
                    s_o = (max_raw - min_o_score) / range_o
            
            # Tính Base Score
            s_base = weights.visual * s_v + weights.asr * s_a + weights.ocr * s_o
            
            # Tính Total Score (Multiplicative Boosting)
            f.total_score = float(s_base * (1.0 + weights.asr * s_a) * (1.0 + weights.ocr * s_o))
            
            # Cập nhật lại các trường score để lưu vết chuẩn hóa
            f.score_visual = s_v
            f.score_asr = s_a
            f.score_ocr = s_o
            
            result.append(f)
            
        result.sort(key=lambda f: f.total_score, reverse=True)
        return result

    def diversity_rank(self, scored_frames: List[ScoredFrame], top_k: int = 100) -> DiversityRankedResult:
        self.logger.info(f"[Alignment:Diversity] Ranking {len(scored_frames)} frames")
        
        seen_videos = set()
        diverse_top = []
        remaining = []
        
        for frame in scored_frames:
            vid = self.temporal_db.get_video_id(frame.frame_id)
            if len(diverse_top) < 5:
                if vid not in seen_videos:
                    diverse_top.append(frame)
                    seen_videos.add(vid)
                else:
                    remaining.append(frame)
            else:
                remaining.append(frame)
                
        if len(diverse_top) < 5:
            need = 5 - len(diverse_top)
            diverse_top.extend(remaining[:need])
            remaining = remaining[need:]
            
        final_list = (diverse_top + remaining)[:top_k]
        
        ranked_frames = []
        for f in final_list:
            ranked_frames.append(FrameResult(
                frame_id=f.frame_id,
                video_id=self.temporal_db.get_video_id(f.frame_id),
                timestamp=self.temporal_db.get_timestamp(f.frame_id),
                score=f.total_score
            ))
            
        return DiversityRankedResult(
            ranked_frames=ranked_frames,
            diversity_enforced_top_k=5,
            unique_videos_in_top=len(set(f.video_id for f in ranked_frames[:5]))
        )

    def sequence_align(self, sub_queries: List[str], candidate_frames_per_event: List[List[ScoredFrame]], top_k: int = 10) -> List[SequenceAlignmentResult]:
        self.logger.info(f"[Alignment:DTW] Align {len(sub_queries)} events chronologically")
        if not candidate_frames_per_event or not any(candidate_frames_per_event): return []
        
        N = len(sub_queries)
        video_candidates = {}
        for event_idx, frames in enumerate(candidate_frames_per_event):
            for f in frames:
                vid = self.temporal_db.get_video_id(f.frame_id)
                if vid not in video_candidates:
                    video_candidates[vid] = [[] for _ in range(N)]
                video_candidates[vid][event_idx].append(f)
                
        valid_sequences = []
        for vid, event_lists in video_candidates.items():
            # Lọc bớt frame trùng timestamp (nếu có) và sắp xếp theo thời gian
            for i in range(N):
                # Sử dụng dict để lọc trùng timestamp, giữ frame điểm cao nhất
                ts_dict = {}
                for f in event_lists[i]:
                    ts = self.temporal_db.get_timestamp(f.frame_id)
                    if ts not in ts_dict or ts_dict[ts].total_score < f.total_score:
                        ts_dict[ts] = f
                
                unique_frames = list(ts_dict.values())
                unique_frames.sort(key=lambda x: self.temporal_db.get_timestamp(x.frame_id))
                event_lists[i] = unique_frames
                
            # Nếu có bất kỳ sự kiện nào trống frame -> Hủy video này (không fallback)
            if any(not lst for lst in event_lists):
                continue
                
            # Quy hoạch động Viterbi
            # dp[i][j] = (max_score, prev_idx)
            dp = []
            for i in range(N):
                dp.append([(float('-inf'), -1)] * len(event_lists[i]))
                
            # Khởi tạo cho sự kiện E1
            for j, f in enumerate(event_lists[0]):
                dp[0][j] = (f.total_score, -1)
                
            alpha = 0.00001 # Temporal penalty multiplier (rất nhỏ để ưu tiên điểm FAISS)
            
            # Duyệt các sự kiện tiếp theo
            for i in range(1, N):
                for j, curr_f in enumerate(event_lists[i]):
                    curr_ts = self.temporal_db.get_timestamp(curr_f.frame_id)
                    max_val = float('-inf')
                    best_prev = -1
                    
                    for k, prev_f in enumerate(event_lists[i-1]):
                        prev_ts = self.temporal_db.get_timestamp(prev_f.frame_id)
                        if curr_ts > prev_ts: # Khôi phục lại điều kiện NGHIÊM NGẶT (bắt buộc khác frame)
                            gap = curr_ts - prev_ts
                            penalty = alpha * gap
                            score = dp[i-1][k][0] + curr_f.total_score - penalty
                            if score > max_val:
                                max_val = score
                                best_prev = k
                                
                    dp[i][j] = (max_val, best_prev)
                    
            # Tìm trạng thái kết thúc tốt nhất ở E_N
            best_final_idx = -1
            best_final_score = float('-inf')
            for j in range(len(event_lists[N-1])):
                if dp[N-1][j][0] > best_final_score:
                    best_final_score = dp[N-1][j][0]
                    best_final_idx = j
                    
            if best_final_idx != -1 and best_final_score > float('-inf'):
                # Truy vết (Backtracking)
                curr_idx = best_final_idx
                sequence = []
                for i in range(N-1, -1, -1):
                    sequence.append(event_lists[i][curr_idx])
                    curr_idx = dp[i][curr_idx][1]
                    
                sequence.reverse()
                valid_sequences.append({
                    "video_id": vid,
                    "frames": sequence,
                    "score": best_final_score
                })
                
        valid_sequences.sort(key=lambda x: x["score"], reverse=True)
        
        results = []
        for seq in valid_sequences[:top_k]:
            results.append(SequenceAlignmentResult(
                video_id=seq["video_id"],
                aligned_frame_ids=[f.frame_id for f in seq["frames"]],
                aligned_timestamps=[self.temporal_db.get_timestamp(f.frame_id) for f in seq["frames"]],
                alignment_score=seq["score"],
                alignment_cost=0.0
            ))
            
        return results


# =====================================================================
# Agent 6: SupremeJudgeAgent
# =====================================================================

class SupremeJudgeAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__("SupremeJudge")

    def execute(self, *args, **kwargs):
        pass

    def execute_vqa(
        self,
        question: str,
        top_frames: List[FrameResult],
        asr_matches: List[Any] = None,
        ocr_tracks: List[Any] = None,
        asr_db: Optional[AsrDB] = None,
        ocr_db: Optional[OcrTemporalDB] = None,
        temporal_db: Optional[TemporalDB] = None,
        top_k: int = TOP_K_FINAL,
        **kwargs
    ) -> List[VLMResult]:
        """
        Multimodal Q&A Evaluation:
        1. Đọc toàn bộ Lời thoại (ASR) + OCR của từng video ứng viên.
        2. Nếu câu hỏi yêu cầu quan sát trực quan hoặc Text LLM chưa tìm thấy chi tiết, quét trực tiếp hình ảnh keyframes của video qua VLM.
        3. Thực thi song song (Parallel execution) để phản hồi siêu tốc < 1.5s.
        """
        eval_top_k = min(top_k, 5)
        self.logger.info(f"[SupremeJudge:VQA] Đang xử lý QnA: '{question}' (Top {eval_top_k} candidate videos)")
        asr_matches = asr_matches or []
        ocr_tracks = ocr_tracks or []

        target_frames = top_frames[:eval_top_k]
        
        # Gom các unique video_id
        unique_vids = []
        seen_vids = set()
        for f in target_frames:
            if f.video_id not in seen_vids:
                seen_vids.add(f.video_id)
                unique_vids.append(f)

        def _evaluate_single_video(frame_obj: FrameResult) -> Tuple[str, str]:
            vid = frame_obj.video_id
            full_asr = asr_db.get_transcript_for_video(vid) if asr_db else ""
            if not full_asr:
                vid_asr_list = [m.text for m in asr_matches if getattr(m, 'video_id', '') == vid][:6]
                full_asr = "; ".join(vid_asr_list)
            
            full_ocr = ocr_db.get_ocr_for_video(vid) if ocr_db else ""
            if not full_ocr:
                vid_ocr_list = [t.text for t in ocr_tracks if getattr(t, 'video_id', '') == vid][:6]
                full_ocr = "; ".join(vid_ocr_list)
                
            if len(full_asr) > 12000:
                full_asr = full_asr[:12000] + "..."
            if len(full_ocr) > 3000:
                full_ocr = full_ocr[:3000] + "..."
                
            ctx_parts = []
            if full_asr:
                ctx_parts.append(f"=== LỜI THOẠI / PHÓNG SỰ (ASR) ===\n{full_asr}")
            if full_ocr:
                ctx_parts.append(f"=== CHỮ TRÊN MÀN HÌNH (OCR) ===\n{full_ocr}")
            ctx = "\n\n".join(ctx_parts)
            
            prompt_text = (
                f"Ngữ cảnh từ video {vid}:\n{ctx}\n\n"
                f"Câu hỏi: {question}\n\n"
                f"Yêu cầu: Trả lời câu hỏi một cách trực tiếp, rất ngắn gọn (chỉ từ khóa, tên địa danh hoặc dòng thơ, tối đa 15 từ). Tuyệt đối không giải thích dài dòng."
            )
            vqa_dict = real_vlm_vqa("", ctx, prompt_text)
            ans = vqa_dict.get("answer", "").strip()
            
            # Kiểm tra xem câu trả lời text có bị thiếu thông tin hoặc câu hỏi có yếu tố thị giác không
            is_uninformative = (
                not ans or 
                "không có thông tin" in ans.lower() or 
                "không chỉ định rõ" in ans.lower() or 
                "không được đề cập" in ans.lower() or 
                "lỗi vlm" in ans.lower()
            )
            is_visual_query = bool(re.search(r'\bxã\b|\bhuyện\b|\bphông bạt\b|\bbảng hiệu\b|\báo\b|\bmàu\b|\bchữ\b|\bbackdrop\b|\blogo\b|\bxe\b|\bbiển số\b', question.lower()))
            
            if is_uninformative or is_visual_query:
                # Quét trực quan các keyframes của video qua VLM (Gemini Flash-Lite)
                keyframe_imgs = []
                video_kf_dir = Path(KEYFRAMES_DIR) / vid
                if video_kf_dir.exists():
                    all_imgs = sorted(list(video_kf_dir.glob("*.jpg")))
                    if len(all_imgs) <= 10:
                        keyframe_imgs = all_imgs
                    else:
                        step = max(1, len(all_imgs) // 10)
                        keyframe_imgs = all_imgs[::step][:10]
                elif getattr(frame_obj, 'keyframe_path', None):
                    p = Path(KEYFRAMES_DIR) / frame_obj.keyframe_path
                    if p.exists():
                        keyframe_imgs = [p]
                        
                if keyframe_imgs:
                    vlm_ans = call_vlm_multi_images(
                        keyframe_imgs,
                        f"Dưới đây là các khung hình tiêu biểu từ video {vid}. Hãy quan sát kỹ hình ảnh, phông bạt sân khấu, bảng hiệu, băng rôn, áo và trả lời câu hỏi sau một cách trực tiếp, ngắn gọn nhất (chỉ tên địa danh, số lượng hoặc từ khóa, tối đa 10 từ): '{question}'"
                    )
                    if vlm_ans and "không có thông tin" not in vlm_ans.lower() and "lỗi vlm" not in vlm_ans.lower():
                        ans = vlm_ans.strip()
                        
            return vid, (ans if ans else "Không có thông tin")

        import concurrent.futures
        video_answers = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(unique_vids) or 1)) as executor:
            future_to_vid = {executor.submit(_evaluate_single_video, f): f.video_id for f in unique_vids}
            for future in concurrent.futures.as_completed(future_to_vid):
                try:
                    v_id, ans_text = future.result()
                    video_answers[v_id] = ans_text
                except Exception as e:
                    self.logger.error(f"[SupremeJudge:VQA] Error evaluating video: {e}")
                    
        results = []
        for f in target_frames:
            ans_text = video_answers.get(f.video_id, "Không có thông tin")
            results.append(VLMResult(
                frame_id=f.frame_id,
                vlm_score=0.95,
                answer=ans_text
            ))
        return results

    def execute_trake_refine(self, sub_queries: List[str], aligned_frame_ids: List[str]) -> List[VLMResult]:
        self.logger.info("[SupremeJudge:TRAKE] Refining keyframes")
        refined = mock_vlm_refine_keyframe(aligned_frame_ids, sub_queries)
        return [VLMResult(frame_id=r["refined_frame_id"], vlm_score=r["confidence"]) for r in refined]
