"""
YouTube Transkript Servisi
--------------------------
YouTube videolarinin Turkce transkriptlerini ceker.
Oncelik: yt-dlp (Chrome cookies ile IP engeli aser) → youtube-transcript-api (fallback)
"""

import re
import json
import os
import sys
import tempfile
import subprocess
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi

ytt_api = YouTubeTranscriptApi()

_SCRIPTS = Path(sys.executable).parent
YTDLP_BIN = str(_SCRIPTS / "yt-dlp.exe") if (_SCRIPTS / "yt-dlp.exe").exists() else "yt-dlp"
COOKIES_FILE = Path(__file__).parent.parent / "youtube_cookies.txt"


def extract_video_id(url: str) -> str:
    patterns = [
        r'(?:v=)([a-zA-Z0-9_-]{11})',
        r'(?:youtu\.be/)([a-zA-Z0-9_-]{11})',
        r'(?:embed/)([a-zA-Z0-9_-]{11})',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Gecersiz YouTube URL'si: {url}")


def _fetch_via_ytdlp(video_id: str) -> dict | None:
    """yt-dlp + browser cookies ile otomatik altyazi indir."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            YTDLP_BIN,
            "--write-auto-sub",
            "--sub-lang", "tr",
            "--sub-format", "json3",
            "--skip-download",
            "--js-runtimes", "node",
            "--remote-components", "ejs:github",
            "--no-warnings",
            "-o", os.path.join(tmpdir, "%(id)s"),
            url,
        ]
        if COOKIES_FILE.exists():
            cmd += ["--cookies", str(COOKIES_FILE)]
        result = subprocess.run(cmd, capture_output=True, text=True)

        # Dosyayi bul
        sub_file = os.path.join(tmpdir, f"{video_id}.tr.json3")
        if not os.path.exists(sub_file):
            candidates = [f for f in os.listdir(tmpdir) if f.endswith(".json3")]
            if not candidates:
                return None
            sub_file = os.path.join(tmpdir, candidates[0])

        with open(sub_file, encoding="utf-8") as f:
            data = json.load(f)

        texts = []
        segments = []
        t = 0.0
        for event in data.get("events", []):
            segs = event.get("segs", [])
            start = event.get("tStartMs", 0) / 1000.0
            dur   = event.get("dDurationMs", 0) / 1000.0
            chunk = " ".join(s.get("utf8", "").strip() for s in segs if s.get("utf8", "").strip() not in ("", "\n"))
            if chunk:
                texts.append(chunk)
                segments.append({"text": chunk, "start": start, "duration": dur})

        full_text = " ".join(texts)
        if not full_text.strip():
            return None

        return {
            "video_id": video_id,
            "text": full_text,
            "segments": segments,
            "language": "tr",
            "is_auto_generated": True,
        }


def _fetch_via_api(video_id: str) -> dict:
    """youtube-transcript-api ile fallback."""
    try:
        transcript = ytt_api.fetch(video_id, languages=["tr"])
        lang = "tr"
    except Exception:
        transcript_list = ytt_api.list(video_id)
        available = list(transcript_list)
        if not available:
            raise ValueError(f"Video {video_id} icin hic altyazi bulunamadi.")
        first_lang = available[0].language_code
        transcript = ytt_api.fetch(video_id, languages=[first_lang])
        lang = first_lang

    snippets = list(transcript)
    texts = []
    segments = []
    for s in snippets:
        texts.append(s.text)
        segments.append({"text": s.text, "start": s.start, "duration": s.duration})

    full_text = " ".join(texts)
    if not full_text.strip():
        raise ValueError(f"Video {video_id} transkripti bos.")

    return {
        "video_id": video_id,
        "text": full_text,
        "segments": segments,
        "language": lang,
        "is_auto_generated": True,
    }


def get_transcript(video_id: str) -> dict:
    """
    Once yt-dlp dener (Chrome cookies - IP engelini aser).
    Basaramazsa youtube-transcript-api'ye dusum yapar.
    """
    try:
        result = _fetch_via_ytdlp(video_id)
        if result:
            return result
    except Exception:
        pass

    try:
        return _fetch_via_api(video_id)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Transkript cekilirken hata olustu: {str(e)}")
