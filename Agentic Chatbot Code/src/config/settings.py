import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyD_B1E1BDSri4vcfSFVG9sqdKv17f9m8VE").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip()

MAX_AGENT_STEPS = 30
MAX_FIX_ATTEMPTS = 30

# For code execution mode (optional)
BLOCKED_CODE_PATTERNS = [
    "import os", "import sys", "subprocess", "socket", "shutil", "pathlib",
    "open(", "__import__", "eval(", "exec(", "pip ", "apt ", "conda ",
]
