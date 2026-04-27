import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 미설치 시 환경변수 직접 설정 필요

# PUBG Open API 키 (.env 파일 또는 환경변수로 설정)
# 미설정 시 collect/sample 명령 실행 시점에 EnvironmentError 발생
API_KEY: str | None = os.getenv("PUBG_API_KEY")

BASE_URL = "https://api.pubg.com/shards"
DEFAULT_SHARD = "steam"           # PC Steam 서버
REQUEST_DELAY = 6.1               # API rate limit: 10 req/min

# 클러스터링 설정
N_CLUSTERS = 4
RANDOM_STATE = 42

# A/B 테스트 설정
AB_SPLIT_RATIO = 0.5              # A그룹 비율
SIGNIFICANCE_LEVEL = 0.05

# 피처 목록 (정규화 대상)
FEATURE_COLS = [
    "kills_per_game",
    "damage_per_game",
    "survival_time_per_game",
    "win_rate",
    "top10_rate",
    "kda",
]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
