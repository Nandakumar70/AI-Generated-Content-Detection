import asyncio
import base64
from html.parser import HTMLParser
import io
from typing import List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from Backend.image_detector import analyze_image_bytes
from Backend.text_detector import SentenceScore, analyze_text_detailed

router = APIRouter()

MAX_REMOTE_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB safety cap


class _VisibleTextExtractor(HTMLParser):
    """Extracts clean visible prose from an HTML document, ignoring script/style/nav blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg", "nav", "footer", "header") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            cleaned = " ".join(data.split())
            if len(cleaned) >= 3:
                self._chunks.append(cleaned)

    def get_text(self) -> str:
        return " ".join(self._chunks)


class VerifyUrlRequest(BaseModel):
    image_url: Optional[str] = None
    url: Optional[str] = None
    text: Optional[str] = None


class VerifyUrlResponse(BaseModel):
    mode: str
    source: str
    prediction: str
    confidence_score: float
    real_probability: float
    ai_probability: float
    sha256_hash: str = ""
    has_exif: bool = False
    has_ai_metadata: bool = False
    has_text: bool = False
    extracted_text: str = ""
    text_prediction: str = ""
    text_confidence: float = 0.0
    multimodal_verdict: str = ""
    xai_source_base64: str = ""
    xai_heatmap_base64: str = ""
    xai_method: str = ""
    burstiness_score: float = 0.0
    perplexity_index: float = 0.0
    sentences: List[SentenceScore] = []


async def _fetch_image_bytes_in_memory(image_url: str) -> tuple[bytes, str]:
    """Downloads an image URL (or decodes a data URI) asynchronously into memory."""
    url = image_url.strip()

    if url.startswith("data:"):
        if "," not in url:
            raise HTTPException(status_code=400, detail="Malformed data URI.")
        header, b64_payload = url.split(",", 1)
        if ";base64" not in header.lower():
            raise HTTPException(status_code=400, detail="Only base64 image data URIs are supported.")
        try:
            raw = base64.b64decode(b64_payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {exc}")
        if len(raw) > MAX_REMOTE_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 15MB limit.")
        return raw, "embedded-image.png"

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Only valid http:// or https:// image URLs are supported.")

    filename = parsed.path.rsplit("/", 1)[-1] or "remote-image.jpg"

    headers = {
        "User-Agent": "VeritasAI-BrowserExtension/1.0",
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers=headers) as client:
            async with client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Failed to download image (HTTP {response.status_code}).",
                    )

                buffer = io.BytesIO()
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_REMOTE_IMAGE_BYTES:
                        raise HTTPException(status_code=413, detail="Remote image exceeds 15MB limit.")
                    buffer.write(chunk)
                image_bytes = buffer.getvalue()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=400, detail=f"Error fetching image URL: {exc}")

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Target URL did not return a valid image.")

    return image_bytes, filename


async def _fetch_webpage_text(target_url: str) -> str:
    """Downloads a webpage asynchronously and extracts visible text for AI audit."""
    parsed = urlparse(target_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Only valid http:// or https:// URLs are supported.")

    headers = {"User-Agent": "VeritasAI-Auditor/1.0"}
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers=headers) as client:
            resp = await client.get(target_url.strip())
            if resp.status_code >= 400:
                raise HTTPException(status_code=400, detail=f"Target URL returned HTTP {resp.status_code}.")
            ctype = resp.headers.get("content-type", "").lower()
            if ctype.startswith("image/"):
                raise HTTPException(status_code=400, detail="URL points to an image; use Media Scan to inspect images.")
            raw_text = resp.text[:250_000]
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=400, detail=f"Error fetching URL: {exc}")

    parser = _VisibleTextExtractor()
    parser.feed(raw_text)
    extracted = parser.get_text().strip()
    if len(extracted) < 20:
        raise HTTPException(status_code=400, detail="Could not extract enough readable text from that page.")
    return extracted[:4000]


@router.post("/verify-url", response_model=VerifyUrlResponse)
async def verify_url(req: VerifyUrlRequest):
    if req.image_url and req.image_url.strip():
        image_bytes, filename = await _fetch_image_bytes_in_memory(req.image_url)
        result = await asyncio.to_thread(analyze_image_bytes, image_bytes, filename)
        return VerifyUrlResponse(
            mode="image",
            source=req.image_url.strip(),
            prediction=result.prediction,
            confidence_score=result.confidence_score,
            real_probability=result.real_probability,
            ai_probability=result.ai_probability,
            sha256_hash=result.sha256_hash,
            has_exif=result.has_exif,
            has_ai_metadata=result.has_ai_metadata,
            has_text=result.has_text,
            extracted_text=result.extracted_text,
            text_prediction=result.text_prediction,
            text_confidence=result.text_confidence,
            multimodal_verdict=result.multimodal_verdict,
            xai_source_base64=result.xai_source_base64,
            xai_heatmap_base64=result.xai_heatmap_base64,
            xai_method=result.xai_method,
        )

    audit_link = req.url.strip() if req.url and req.url.strip() else None
    if audit_link:
        extracted = await _fetch_webpage_text(audit_link)
        text_res = await asyncio.to_thread(analyze_text_detailed, extracted)
        return VerifyUrlResponse(
            mode="text",
            source=audit_link,
            prediction=text_res["prediction"],
            confidence_score=text_res["confidence_score"],
            real_probability=text_res["real_probability"],
            ai_probability=text_res["ai_probability"],
            extracted_text=extracted[:1000],
            burstiness_score=text_res["burstiness_score"],
            perplexity_index=text_res["perplexity_index"],
            sentences=text_res["sentences"],
        )

    if req.text and req.text.strip():
        clean_text = req.text.strip()
        text_res = await asyncio.to_thread(analyze_text_detailed, clean_text)
        return VerifyUrlResponse(
            mode="text",
            source="selected-text",
            prediction=text_res["prediction"],
            confidence_score=text_res["confidence_score"],
            real_probability=text_res["real_probability"],
            ai_probability=text_res["ai_probability"],
            extracted_text=clean_text[:1000],
            burstiness_score=text_res["burstiness_score"],
            perplexity_index=text_res["perplexity_index"],
            sentences=text_res["sentences"],
        )

    raise HTTPException(status_code=400, detail="Provide 'image_url', 'url', or 'text'.")
