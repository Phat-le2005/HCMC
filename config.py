"""
ATSME v8.1 — Tri-Modal Swarm Architecture
Cấu hình toàn cục: đường dẫn dữ liệu 3 giác quan (Visual, ASR, OCR), tham số hệ thống.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

# =====================================================================
# BASE PATHS
# =====================================================================
BASE_DIR = Path(os.getenv("ATSME_DATA_DIR", r"D:\HCMC"))
ARTIFACTS_DIR = BASE_DIR / "Dataa" / "artifacts"
INDEXES_DIR = ARTIFACTS_DIR / "indexes"

# --- Visual (Mắt) ---
KEYFRAMES_DIR = str(BASE_DIR / "Dataa" / "keyframes" / "keyframes")  # Thư mục gốc chứa ảnh thật
KEYFRAME_MAP_DIR = ARTIFACTS_DIR / "keyframe_btc_full"    # File metadata CSV/Parquet
VISUAL_FAISS_PATH = KEYFRAME_MAP_DIR / "indexes" / "visual" / "l21_visual_btc_flat_ip.faiss"

# --- ASR (Tai) ---
ASR_DIR = INDEXES_DIR / "asr_v3"
ASR_FAISS_PATH = ASR_DIR / "l21_asr_v3_flat_ip.faiss"
ASR_CORPUS_PATH = ASR_DIR / "l21_asr_v3_corpus.parquet"

# --- OCR (Chữ viết) ---
OCR_DIR = INDEXES_DIR / "ocr_temporal_v3_full_tracking"
OCR_FAISS_PATH = OCR_DIR / "l21_ocr_temporal_v3_flat_ip.faiss"
OCR_CORPUS_PATH = OCR_DIR / "l21_ocr_temporal_v3_corpus.parquet"
OCR_TRACKS_PATH = OCR_DIR / "l21_ocr_tracks.parquet"
OCR_DOCUMENTS_PATH = OCR_DIR / "l21_ocr_documents.parquet"


# =====================================================================
# VECTOR SEARCH PARAMETERS (Lấy từ metadata.json thật)
# =====================================================================
CLIP_EMBEDDING_DIM = 512        # Visual
ASR_EMBEDDING_DIM = 384         # ASR (intfloat/multilingual-e5-small)
OCR_EMBEDDING_DIM = 384         # OCR (intfloat/multilingual-e5-small)

TOP_K_SPATIAL = 500             # Số lượng kết quả từ FAISS Visual
TOP_K_ASR = 100                 # Số lượng kết quả từ FAISS ASR
TOP_K_OCR = 100                 # Số lượng kết quả từ FAISS OCR

TOP_K_CLUSTERS = 20             # Số cụm sự kiện trả về
TOP_K_FINAL = 5                 # Số frame cuối cùng cho VLM


# =====================================================================
# DEFAULT WEIGHTS (Metric-Aware Alignment)
# Nếu Commander không cấp weight cụ thể, sẽ dùng default
# =====================================================================
DEFAULT_WEIGHT_VISUAL = 0.5
DEFAULT_WEIGHT_ASR = 0.25
DEFAULT_WEIGHT_OCR = 0.25


# =====================================================================
# ADAPTIVE EARLY EXIT & TEMPORAL CLUSTERING
# =====================================================================
EARLY_EXIT_THRESHOLD = 0.95     # Ngưỡng score để bỏ qua pipeline đầy đủ
TEMPORAL_GAP_SECONDS = 3.0      # Khoảng cách tối đa giữa các frame trong 1 cụm


# =====================================================================
# DIVERSITY RANKER & TRAKE DTW
# =====================================================================
TOP_K_DIVERSITY_SLOTS = 5       # Số vị trí đầu bắt buộc diverse video_id
DEFAULT_RETURN_TOP_K = 100      # Mặc định trả về 100 kết quả cho R@100
DTW_MAX_SHIFT = 3               # Số frame tối đa VLM được dịch chuyển
TRAKE_TOP_K_VIDEOS = 10         # Số video trả về cho TRAKE


# =====================================================================
# EXTERNAL API
# =====================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

LLM_API_KEY = os.getenv("LLM_API_KEY", OPENAI_API_KEY)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", ""))

VLM_API_KEY = os.getenv("VLM_API_KEY", GEMINI_API_KEY)
VLM_MODEL = os.getenv("VLM_MODEL", "gemini-flash-lite-latest")


# =====================================================================
# SERVER
# =====================================================================
SERVER_HOST = os.getenv("ATSME_HOST", os.getenv("SERVER_HOST", "0.0.0.0"))
SERVER_PORT = int(os.getenv("ATSME_PORT", os.getenv("SERVER_PORT", "8000")))
