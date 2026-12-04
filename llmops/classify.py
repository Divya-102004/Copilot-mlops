import os
import json
import csv
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

from llmops.config import get_active_prompt, PROMPT_VERSION, PROMPT_FILES

# Load environment variables
load_dotenv()

# Azure OpenAI client
client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# CSV logging
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

LOG_FILE = OUTPUT_DIR / "llm_traces.csv"

FIELDS = [
    "timestamp",
    "prompt_version",
    "input",
    "output",
    "response_time",
    "status"
]

def log_request(complaint, output, response_time, status,version):

    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now().isoformat(),
            "prompt_version": version,
            "input": complaint,
            "output": json.dumps(output),
            "response_time": round(response_time, 3),
            "status": status
        })


def classify_complaint(complaint, prompt_version=None):

    start_time = time.perf_counter()

    output = {}

    try:

        # Load active prompt
        version = prompt_version or PROMPT_VERSION
        if version not in PROMPT_FILES:
             raise ValueError(f"Invalid prompt version: {version}")

        # Load selected prompt
        if prompt_version is None:
             prompt = get_active_prompt()
        else:
             prompt_path = PROMPT_FILES[version]
             prompt = prompt_path.read_text(encoding="utf-8")
             prompt = prompt.replace("{complaint}", complaint)

        # Actual LLM request
        response = client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[{
                        "role": "user",
                        "content": prompt
        }
    ],
    max_completion_tokens=300
)
        result = response.choices[0].message.content

        # Parse JSON response
        output = json.loads(result)

        status = "SUCCESS"

        return output

    except Exception as error:

        output = {"error": str(error)}

        status = "FAILURE"

        print("LLM Error:", error)

        return output

    finally:

        response_time = time.perf_counter() - start_time

        log_request(
            complaint,
            output,
            response_time,
            status,
            version
        )

        print("Prompt version:", version)
        print("Response time:", round(response_time, 3), "seconds")
        print("Status:", status)


# Test three actual complaints
if __name__ == "__main__":

    complaints = [
        "My laptop is not connecting to Wi-Fi.",
        "I cannot access my company email.",
        "My laptop screen is flickering continuously."
    ]

    for complaint in complaints:

        print("\n========== IT COMPLAINT ==========")

        print("Input:", complaint)

        result = classify_complaint(complaint)

        print("LLM Output:", result)
