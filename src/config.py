# src/config.py
# Параметри варіанта 3 (таблиця 6.1 методичних вказівок)
VARIANT = 3
DOC_PATH = "data/document.pdf"   # Introduction to Computer Science (OpenStax), 939 стор.
EMB_MODEL = "BAAI/bge-small-en-v1.5"   # d = 384, max_seq_length = 512
QUERY_PREFIX, PASSAGE_PREFIX = "", ""  # bge-small-en-v1.5 використовується без префіксів
CHUNKS = {"A": (256, 32), "B": (512, 64)}  # (chunk_size, chunk_overlap) у токенах

LLM_MODEL = "qwen2.5:3b"         # модель Ollama
OLLAMA_URL = "http://127.0.0.1:11435"  # окремий екземпляр Ollama (моделі на диску D:)
LLM_NUM_CTX = 4096               # контекстне вікно LLM, токенів
LLM_NUM_GPU = None               # None = Ollama сама розміщує шари (усі 37 на GPU RTX 3050 4 ГБ); 0 = лише CPU

# Вибір за кроком 6 (eval/retrieval_metrics.csv, графіки 03 і 04):
RAG_CONFIG = "A"     # A-dense: Hit@5 = 1,00 (A-hybrid лише 0,83)
RETR_METHOD = "dense"
TOP_K = 5            # кількість чанків у контексті: з k = 5 крива A-dense виходить на плато 1,0
THRESHOLD = 0.70     # поріг відмови: мінімум top-1 серед запитань з відповіддю 0,712, 0 хибних відмов
SEED = VARIANT
