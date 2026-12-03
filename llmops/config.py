import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

PROMPT_DIR = BASE_DIR / "prompts"


PROMPT_VERSION = os.getenv(
    "ACTIVE_PROMPT_VERSION", "v2"
)

PROMPT_FILES = {
    "v1": PROMPT_DIR / "prompt_v1.txt",
    "v2": PROMPT_DIR / "prompt_v2.txt"
}


def get_active_prompt():

    if PROMPT_VERSION not in PROMPT_FILES:
        raise ValueError("Invalid prompt version")

    with open(PROMPT_FILES[PROMPT_VERSION], "r") as file:
        return file.read()