import os
import logging
from dotenv import load_dotenv
from google import genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

client = genai.Client(api_key=api_key)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Document(BaseModel):
    content: str
    mode: Optional[str] = "text"       # text | youtube | file
    action: Optional[str] = "analyze"  # analyze | summarize | translate | quiz | chat
    extra: Optional[str] = ""          # e.g. target language for translate


def get_transcript(url: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        import re
        match = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
        if not match:
            return ""
        video_id = match.group(1)
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["vi", "en"])
        return " ".join([t["text"] for t in transcript])
    except Exception as e:
        logger.warning(f"Transcript unavailable: {e}")
        return ""


def build_prompt(doc: Document, transcript: str = "") -> str:
    content = transcript if transcript else doc.content

    if doc.action == "summarize":
        return f"Hãy tóm tắt đoạn văn bản sau thành các ý chính ngắn gọn, súc tích bằng tiếng Việt:\n\n{content}"

    elif doc.action == "translate":
        lang = doc.extra if doc.extra else "English"
        return f"Hãy dịch toàn bộ văn bản sau sang {lang}, giữ nguyên ý nghĩa và văn phong:\n\n{content}"

    elif doc.action == "quiz":
        return (
            f"Dựa trên nội dung sau, hãy tạo 5 câu hỏi trắc nghiệm (4 lựa chọn A/B/C/D) "
            f"kèm đáp án đúng. Trình bày rõ ràng từng câu:\n\n{content}"
        )

    elif doc.action == "chat":
        return doc.content  # free chat, send as-is

    else:  # analyze (default)
        if doc.mode == "youtube":
            source = "transcript video YouTube" if transcript else "link YouTube"
            return (
                f"Dựa trên {source} sau, hãy phân tích: chủ đề chính, nội dung quan trọng, "
                f"điểm nổi bật và nhận xét tổng quan bằng tiếng Việt:\n\n{content}"
            )
        elif doc.mode == "file":
            return (
                f"Hãy phân tích nội dung file sau: tóm tắt, chủ đề chính, "
                f"điểm mạnh/yếu và nhận xét tổng quan bằng tiếng Việt:\n\n{content}"
            )
        else:
            return (
                f"Hãy phân tích đoạn văn bản sau: tóm tắt nội dung, xác định chủ đề, "
                f"điểm mạnh, điểm yếu, cơ hội và rủi ro nếu có. Bằng tiếng Việt:\n\n{content}"
            )


@app.post("/analyze")
def analyze_text(doc: Document):
    try:
        transcript = ""
        if doc.mode == "youtube" and doc.action != "chat":
            transcript = get_transcript(doc.content)

        prompt = build_prompt(doc, transcript)
        used_transcript = bool(transcript)

        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
        )
        logger.info(f"Done. mode={doc.mode} action={doc.action} transcript={used_transcript}")
        return {
            "analysis": response.text,
            "used_transcript": used_transcript,
        }
    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", port=8000, reload=True)