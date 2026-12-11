"""
ATSME v8.1 — Module 3: Tri-Modal Orchestration (Production)
=====================================================================
Điều phối 6-Agent Pipeline với 3 luồng giác quan: Visual, ASR, OCR.
Phục vụ ảnh thật từ keyframe_btc_full và Dashboard UI.
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Union

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from agents import (
    AlignmentAgent,
    ASRAgent,
    CommanderAgent,
    OCRTemporalAgent,
    SupremeJudgeAgent,
    VisualSpatialAgent,
)
from config import KEYFRAMES_DIR, SERVER_HOST, SERVER_PORT
from database import AsrDB, OcrTemporalDB, SymbolicDB, TemporalDB, VisualDB
from schemas import (
    FrameResult,
    KISItem,
    KISResponse,
    QnAItem,
    QnAResponse,
    QnAskRequest,
    QnAskResponse,
    QueryRequest,
    QueryType,
    TRAKEItem,
    TRAKEResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("atsme.main")

# =====================================================================
# Databases & Agents
# =====================================================================
temporal_db = TemporalDB()
symbolic_db = SymbolicDB()
visual_db = VisualDB()
asr_db = AsrDB()
ocr_db = OcrTemporalDB()

commander = CommanderAgent()
visual = VisualSpatialAgent(visual_db)
asr = ASRAgent(asr_db)
ocr = OCRTemporalAgent(ocr_db)
alignment = AlignmentAgent(temporal_db)
judge = SupremeJudgeAgent()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Khởi động ATSME v8.1 Tri-Modal Swarm (Production)...")
    temporal_db.load()
    symbolic_db.load()
    visual_db.load(temporal_db)  # Truyền TemporalDB để lấy frame_ids thật
    asr_db.load()
    ocr_db.load()
    logger.info(f"📊 Tổng kết: {temporal_db.total_entries} keyframes | ASR: {asr_db.total_vectors} | OCR: {ocr_db.index.ntotal if ocr_db.index else 0}")
    yield
    logger.info("Tắt ATSME v8.1...")

app = FastAPI(title="ATSME v8.1 Tri-Modal Swarm", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Mount static files
os.makedirs("ui", exist_ok=True)
app.mount("/dashboard", StaticFiles(directory="ui", html=True), name="ui")

# Mount ảnh keyframe thật từ keyframe_btc_full (L21_V001/001.jpg, ...)
os.makedirs(KEYFRAMES_DIR, exist_ok=True)
app.mount("/images", StaticFiles(directory=KEYFRAMES_DIR), name="images")

@app.get("/")
async def root():
    return RedirectResponse(url="/dashboard/")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "8.1",
        "visual_loaded": visual_db._loaded and visual_db.total_vectors > 0,
        "asr_loaded": asr_db._loaded and asr_db.total_vectors > 0,
        "ocr_loaded": ocr_db._loaded and bool(ocr_db.index and ocr_db.index.ntotal > 0),
    }


@app.get("/stats")
async def stats():
    return {
        "keyframes": temporal_db.total_entries,
        "visual_vectors": visual_db.total_vectors,
        "asr_vectors": asr_db.total_vectors,
        "ocr_vectors": ocr_db.index.ntotal if ocr_db.index else 0,
    }


def _run_tri_modal_stages(query_text: str, parsed_query):
    w = parsed_query.dynamic_weights
    asr_exact = (parsed_query.ocr_exact_strings or []) + (parsed_query.detected_entities or [])
    
    visual_frames = visual.execute(parsed_query.visual_queries) if w.visual > 0 else []
    asr_matches = asr.execute(parsed_query.asr_query, exact_strings=asr_exact) if w.asr > 0 else []
    ocr_tracks = ocr.execute(parsed_query.ocr_query, exact_strings=asr_exact) if w.ocr > 0 else []
    
    fused_frames = alignment.fuse_scores(visual_frames, asr_matches, ocr_tracks, w)
    return fused_frames, asr_matches, ocr_tracks


@app.post("/search")
async def search(request: QueryRequest) -> Union[KISResponse, QnAResponse, TRAKEResponse]:
    start = time.perf_counter()
    logger.info(f"\n{'━' * 60}\n🔍 Query: '{request.query_text}'\n{'━' * 60}")
    
    try:
        parsed = commander.execute(request.query_text, request.query_type_hint.value if request.query_type_hint else None)
        fused_frames, asr_matches, ocr_tracks = _run_tri_modal_stages(request.query_text, parsed)
        
        elapsed = (time.perf_counter() - start) * 1000
        
        if not fused_frames:
            return KISResponse(query_text=request.query_text, query_type=parsed.query_type, pipeline_mode="empty", latency_ms=elapsed)
            
        if parsed.query_type in (QueryType.KIS, QueryType.QNA):
            div_res = alignment.diversity_rank(fused_frames, top_k=request.top_k)
            
            if parsed.query_type == QueryType.QNA:
                # 1. Trích xuất từ khóa thực thể đặc thù cho Q&A (ví dụ: FANA, Nguyễn Trung Trực, từ trong ngoặc kép)
                import re
                exact_terms = []
                quotes = re.findall(r'[“"”\']([^“"”\']{2,})[“"”\']', request.query_text)
                for q in quotes:
                    exact_terms.append(q.strip())
                acronyms = re.findall(r'\b[A-Z]{3,}\b', request.query_text)
                for a in acronyms:
                    if a not in exact_terms:
                        exact_terms.append(a)
                if parsed.detected_entities:
                    for e in parsed.detected_entities:
                        if e not in exact_terms and len(e) >= 3:
                            exact_terms.append(e)
                if parsed.ocr_exact_strings:
                    for s in parsed.ocr_exact_strings:
                        if s not in exact_terms and len(s) >= 2:
                            exact_terms.append(s)
                            
                prioritized_vids = []
                if exact_terms:
                    for m in asr_matches:
                        if getattr(m, 'score', 0) >= 1.0 and m.video_id not in prioritized_vids:
                            prioritized_vids.append(m.video_id)
                    for t in ocr_tracks:
                        if getattr(t, 'score', 0) >= 1.0 and t.video_id not in prioritized_vids:
                            prioritized_vids.append(t.video_id)
                            
                qna_ranked = list(div_res.ranked_frames)
                if prioritized_vids:
                    matched_frames = [f for f in qna_ranked if f.video_id in prioritized_vids]
                    other_frames = [f for f in qna_ranked if f.video_id not in prioritized_vids]
                    for p_vid in prioritized_vids:
                        if not any(f.video_id == p_vid for f in matched_frames):
                            closest_fid = temporal_db.get_closest_frame_id(p_vid, 0.0)
                            if closest_fid:
                                matched_frames.append(FrameResult(
                                    frame_id=closest_fid,
                                    video_id=p_vid,
                                    timestamp=temporal_db.get_timestamp(closest_fid),
                                    score=10.0
                                ))
                    qna_ranked = matched_frames + other_frames

                vlm_res = judge.execute_vqa(
                    request.query_text, 
                    qna_ranked, 
                    asr_matches, 
                    ocr_tracks, 
                    asr_db=asr_db, 
                    ocr_db=ocr_db, 
                    temporal_db=temporal_db,
                    top_k=min(request.top_k, 10)
                )
                
                results = []
                for frame, vlm in zip(qna_ranked[:len(vlm_res)], vlm_res):
                    img_path = temporal_db.get_image_path(frame.frame_id)
                    results.append(QnAItem(
                        video_id=frame.video_id,
                        frame_id=frame.frame_id,
                        frame_idx=temporal_db.get_frame_idx(frame.frame_id),
                        score=frame.score,
                        timestamp=frame.timestamp,
                        answer=vlm.answer,
                        image_url=f"/images/{img_path}" if img_path else ""
                    ))
                return QnAResponse(query_text=request.query_text, query_type=parsed.query_type, results=results, latency_ms=elapsed)
            else:
                results = []
                for f in div_res.ranked_frames:
                    img_path = temporal_db.get_image_path(f.frame_id)
                    results.append(KISItem(
                        video_id=f.video_id, 
                        frame_id=f.frame_id,
                        frame_idx=temporal_db.get_frame_idx(f.frame_id),
                        score=f.score, 
                        timestamp=f.timestamp,
                        image_url=f"/images/{img_path}" if img_path else ""
                    ))
                return KISResponse(query_text=request.query_text, query_type=parsed.query_type, results=results, latency_ms=elapsed)
                
        elif parsed.query_type == QueryType.TRAKE:
            N_events = len(parsed.sub_queries)
            w = parsed.dynamic_weights
            events_candidate_frames = []
            
            # Hàm phụ trợ gom chung logic
            def search_event(sq, top_k_val, filter_videos=None):
                v_frames = visual.execute([sq], top_k=top_k_val) if w.visual > 0 else []
                if filter_videos:
                    v_frames = [f for f in v_frames if temporal_db.get_video_id(f.frame_id) in filter_videos]
                a_matches = asr.execute(sq) if w.asr > 0 else []
                if filter_videos:
                    a_matches = [m for m in a_matches if getattr(m, 'video_id', '') in filter_videos]
                o_tracks = ocr.execute(sq) if w.ocr > 0 else []
                if filter_videos:
                    o_tracks = [t for t in o_tracks if getattr(t, 'video_id', '') in filter_videos]
                return alignment.fuse_scores(v_frames, a_matches, o_tracks, w)
            
            # Lấy top_k lớn cho tất cả sự kiện để đảm bảo không lọt sổ
            for i in range(N_events):
                sq = parsed.sub_queries[i]
                f_res = search_event(sq, 20000)
                events_candidate_frames.append(f_res)

            dtw_res = alignment.sequence_align(parsed.sub_queries, events_candidate_frames, top_k=request.top_k)
            results = []
            for r in dtw_res:
                img_paths = [temporal_db.get_image_path(fid) for fid in r.aligned_frame_ids]
                img_urls = [f"/images/{p}" if p else "" for p in img_paths]
                results.append(TRAKEItem(
                    video_id=r.video_id,
                    frame_ids=r.aligned_frame_ids,
                    frame_indices=[temporal_db.get_frame_idx(fid) for fid in r.aligned_frame_ids],
                    scores=[],
                    time_range=f"{r.aligned_timestamps[0]}s" if r.aligned_timestamps else "0s",
                    alignment_score=r.alignment_score,
                    image_url=img_urls[0] if img_urls else "",
                    image_urls=img_urls
                ))
            return TRAKEResponse(query_text=request.query_text, query_type=parsed.query_type, results=results, latency_ms=elapsed)
            
    except Exception as e:
        logger.error(f"Lỗi: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/qa/ask", response_model=QnAskResponse)
async def ask_vqa_on_video(req: QnAskRequest) -> QnAskResponse:
    """Hỏi VLM trên một Video cụ thể được người dùng lựa chọn (Human-in-the-Loop)."""
    start = time.perf_counter()
    vid = req.video_id
    fid = req.frame_id or temporal_db.get_closest_frame_id(vid, 0.0) or f"{vid}_0"
    fidx = temporal_db.get_frame_idx(fid)
    
    # 1. Trích xuất toàn bộ ASR transcript và OCR của video được chọn
    full_asr = asr_db.get_transcript_for_video(vid)
    full_ocr = ocr_db.get_ocr_for_video(vid)
    
    ctx_parts = []
    if full_asr:
        ctx_parts.append(f"=== LỜI THOẠI / PHÓNG SỰ (ASR) ===\n{full_asr}")
    if full_ocr:
        ctx_parts.append(f"=== CHỮ TRÊN MÀN HÌNH (OCR) ===\n{full_ocr}")
    ctx = "\n\n".join(ctx_parts)
    
    prompt_text = (
        f"Ngữ cảnh từ video {vid}:\n{ctx}\n\n"
        f"Câu hỏi: {req.query_text}\n\n"
        f"Yêu cầu: Trả lời câu hỏi một cách trực tiếp, rất ngắn gọn (chỉ từ khóa, tên địa danh, số lượng hoặc câu thơ, tối đa 15 từ, không quá 100 ký tự). Tuyệt đối không giải thích dài dòng."
    )
    
    from agents import real_vlm_vqa, call_vlm_multi_images
    import re
    from pathlib import Path
    
    vqa_dict = real_vlm_vqa("", ctx, prompt_text)
    ans = vqa_dict.get("answer", "").strip()
    
    is_uninformative = (
        not ans or 
        "không có thông tin" in ans.lower() or 
        "không chỉ định rõ" in ans.lower() or 
        "không được đề cập" in ans.lower() or 
        "lỗi vlm" in ans.lower()
    )
    is_visual_query = bool(re.search(r'(?i)\bxã\b|\bhuyện\b|\bphông bạt\b|\bbảng hiệu\b|\báo\b|\bmàu\b|\bchữ\b|\bbackdrop\b|\blogo\b|\bxe\b|\bbiển số\b|\bmặc\b|\bđội\b', req.query_text))
    
    if is_uninformative or is_visual_query:
        video_kf_dir = Path(KEYFRAMES_DIR) / vid
        keyframe_imgs = []
        if video_kf_dir.exists():
            all_imgs = sorted(list(video_kf_dir.glob("*.jpg")))
            if len(all_imgs) <= 10:
                keyframe_imgs = all_imgs
            else:
                step = max(1, len(all_imgs) // 10)
                keyframe_imgs = all_imgs[::step][:10]
        if keyframe_imgs:
            vlm_ans = call_vlm_multi_images(
                keyframe_imgs,
                f"Dưới đây là các khung hình từ video {vid}. Hãy quan sát kỹ hình ảnh, phông bạt sân khấu, bảng hiệu, băng rôn, áo và trả lời câu hỏi sau một cách trực tiếp, ngắn gọn nhất (chỉ tên địa danh, số lượng hoặc từ khóa, tối đa 10 từ, không quá 100 ký tự): '{req.query_text}'"
            )
            if vlm_ans and "không có thông tin" not in vlm_ans.lower() and "lỗi vlm" not in vlm_ans.lower():
                ans = vlm_ans.strip()
                
    if not ans:
        ans = "Không tìm thấy thông tin"
        
    ans = ans.replace("\n", " ").replace('"', '').strip()
    if len(ans) > 100:
        ans = ans[:100]
        
    submission_line = f'{vid},{fidx},"{ans}"'
    elapsed = (time.perf_counter() - start) * 1000
    
    return QnAskResponse(
        video_id=vid,
        frame_id=fid,
        frame_idx=fidx,
        answer=ans,
        confidence=0.95,
        submission_line=submission_line,
        latency_ms=elapsed
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host=SERVER_HOST, port=SERVER_PORT)
