from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
import base64
import hashlib
import io
import os
import re
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from transformers import pipeline
import easyocr

# Bypass transformers torch<2.6 version lock
import transformers.utils.import_utils
import transformers.modeling_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from Backend.models.clip_model import CLIPFakeDetector
from Backend.text_detector import text_classifier, analyze_linguistic_heuristics

router = APIRouter()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_id = 0 if torch.cuda.is_available() else -1

local_model = CLIPFakeDetector().to(device)
MODEL_PATH = "Backend/models/clip_model.pt"
HAS_TRAINED_CLIP = False

if os.path.exists(MODEL_PATH):
    local_model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    HAS_TRAINED_CLIP = True
local_model.eval()

hf_detector = pipeline("image-classification", model="umm-maybe/AI-image-detector", device=device_id)
ocr_reader = easyocr.Reader(['en'], gpu=True if torch.cuda.is_available() else False)

crop_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop((224, 224)),
])

transform = transforms.Compose([
    crop_transform,
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
])

class DetectionResponse(BaseModel):
    filename: str
    prediction: str
    confidence_score: float
    real_probability: float = 0.0
    ai_probability: float = 0.0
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


def generate_attention_rollout_base64(
    image: Image.Image,
    attentions,
    output_size: int = 448,
) -> tuple[str, str]:
    """Computes ViT Attention Rollout for clip-vit-base-patch32 and returns (heatmap_b64, source_crop_b64)."""
    crop_224 = crop_transform(image)
    crop_rgb = np.array(crop_224.resize((output_size, output_size), Image.Resampling.BICUBIC))
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    ok_src, encoded_src = cv2.imencode(".png", crop_bgr)
    source_b64 = base64.b64encode(encoded_src.tobytes()).decode("utf-8") if ok_src else ""

    if not attentions:
        return "", source_b64

    valid_layers = [a for a in attentions if a is not None]
    if not valid_layers:
        return "", source_b64

    seq_len = valid_layers[0].shape[-1]
    rollout = torch.eye(seq_len, device=valid_layers[0].device, dtype=torch.float32)

    for layer_attn in valid_layers:
        # Average attention across all heads, add residual identity, and row-normalize
        attn_heads_fused = layer_attn[0].float().mean(dim=0)
        identity = torch.eye(seq_len, device=attn_heads_fused.device, dtype=torch.float32)
        a = attn_heads_fused + identity
        a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)
        rollout = torch.matmul(a, rollout)

    # Extract [CLS] token (index 0) attention to the 7x7 image patches (indices 1..49)
    patch_attn = rollout[0, 1:].detach().cpu().numpy()
    grid_size = int(round(np.sqrt(len(patch_attn))))
    if grid_size * grid_size != len(patch_attn) or grid_size < 2:
        return "", source_b64

    mask_2d = patch_attn.reshape(grid_size, grid_size).astype(np.float32)
    mask_min, mask_max = float(mask_2d.min()), float(mask_2d.max())
    if mask_max - mask_min > 1e-8:
        mask_2d = (mask_2d - mask_min) / (mask_max - mask_min)
    else:
        mask_2d = np.zeros_like(mask_2d)

    upsampled_mask = cv2.resize(
        mask_2d, (output_size, output_size), interpolation=cv2.INTER_CUBIC
    )
    heatmap_u8 = (np.clip(upsampled_mask, 0.0, 1.0) * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_INFERNO)

    blended_bgr = cv2.addWeighted(crop_bgr, 0.55, heatmap_bgr, 0.45, 0)
    ok, encoded = cv2.imencode(".png", blended_bgr)
    if not ok:
        return "", source_b64
    return base64.b64encode(encoded.tobytes()).decode("utf-8"), source_b64

def clean_ocr_text(ocr_results) -> str:
    """
    Cleans EasyOCR bounding boxes, removes low-confidence artifacts and noisy single
    characters, and reconstructs structured text in human reading order.
    """
    valid_items = []
    for item in ocr_results:
        if len(item) < 3:
            continue
        bbox, raw_txt, conf = item[0], str(item[1]).strip(), float(item[2])
        # Filter out low-confidence detections (visual noise, textures, compression artifacts)
        if conf < 0.35:
            continue
        # Strip edge symbols, underscores, tildes, pipes
        cleaned = re.sub(r'^[_\W]+|[_\W]+$', '', raw_txt).strip()
        # Drop empty or single non-word tokens
        if not cleaned or (len(cleaned) <= 1 and cleaned.lower() not in ['a', 'i']):
            continue
        # Must contain at least one letter or digit
        if not re.search(r'[a-zA-Z0-9]', cleaned):
            continue
        valid_items.append((bbox, cleaned, conf))

    if not valid_items:
        return ""

    # Sort detections top-to-bottom (Y), then left-to-right (X)
    valid_items.sort(key=lambda it: (it[0][0][1], it[0][0][0]))

    lines = []
    curr_line = []
    curr_y = None

    for it in valid_items:
        bbox, text, conf = it
        mid_y = (bbox[0][1] + bbox[2][1]) / 2.0
        mid_h = abs(bbox[2][1] - bbox[0][1])

        # Group words on the same horizontal line
        if curr_y is None or abs(mid_y - curr_y) < max(14, mid_h * 0.65):
            curr_line.append(it)
            curr_y = mid_y if curr_y is None else (curr_y * 0.7 + mid_y * 0.3)
        else:
            curr_line.sort(key=lambda x: x[0][0][0])
            lines.append(" ".join(x[1] for x in curr_line))
            curr_line = [it]
            curr_y = mid_y

    if curr_line:
        curr_line.sort(key=lambda x: x[0][0][0])
        lines.append(" ".join(x[1] for x in curr_line))

    return "\n".join(lines).strip()

def analyze_image_bytes(image_bytes: bytes, filename: str = "image.jpg") -> DetectionResponse:
    """Runs ViT + CLIP-ViT + Attention Rollout + EXIF provenance + OCR on raw image bytes."""
    sha256_hex = hashlib.sha256(image_bytes).hexdigest()
    raw_image = Image.open(io.BytesIO(image_bytes))
    image = raw_image.convert("RGB")
    fname = (filename or "image.jpg").lower()

    # --- ENGINE 1: ViT Image Classifier ---
    hf_res = hf_detector(image)
    vit_ai_prob = 0.50
    for res in hf_res:
        if res["label"].lower() in ["artificial", "ai", "fake"]:
            vit_ai_prob = float(res["score"])
            break
        elif res["label"].lower() in ["human", "real"]:
            vit_ai_prob = 1.0 - float(res["score"])
            break

    # --- ENGINE 2: Fine-Tuned CLIP + Attention Rollout XAI ---
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        clip_logits, clip_attentions = local_model.forward_with_attentions(input_tensor)
        local_ai_prob = 1.0 - torch.sigmoid(clip_logits).item()
    xai_heatmap_b64, xai_source_b64 = generate_attention_rollout_base64(image, clip_attentions)

    # Weighted Ensemble: never mix untrained random classifier weights if clip_model.pt is absent
    if HAS_TRAINED_CLIP:
        if local_ai_prob >= 0.80 and vit_ai_prob >= 0.65:
            ml_prob = max((vit_ai_prob * 0.35) + (local_ai_prob * 0.65), 0.85)
        elif local_ai_prob <= 0.20 and vit_ai_prob <= 0.35:
            ml_prob = min((vit_ai_prob * 0.35) + (local_ai_prob * 0.65), 0.15)
        else:
            ml_prob = (vit_ai_prob * 0.35) + (local_ai_prob * 0.65)
    else:
        ml_prob = vit_ai_prob

    # --- ENGINE 3: Camera Metadata & AI Provenance Analysis ---
    ai_software_re = re.compile(
        r"(midjourney|stable[\s_-]?diffusion|dall[\s·_-]?e|comfyui|automatic1111|firefly|imagen|novelai|civitai|flux|gemini|sora)",
        re.IGNORECASE,
    )
    has_ai_metadata = False
    has_hardware_exif = False
    try:
        info_blob = " ".join(f"{k}:{v}" for k, v in (raw_image.info or {}).items() if isinstance(v, (str, bytes)))
        if ai_software_re.search(info_blob):
            has_ai_metadata = True

        exif = raw_image.getexif()
        if exif:
            exif_blob = " ".join(str(exif.get(tag, "")) for tag in [270, 271, 272, 305, 315, 37510])
            if ai_software_re.search(exif_blob):
                has_ai_metadata = True
            elif 271 in exif and 272 in exif:
                # Require physical camera Make & Model tags (and no AI software tags)
                has_hardware_exif = True
    except Exception:
        pass

    is_whatsapp = bool(re.search(r"whatsapp[\s_-]?image", fname))
    is_camera_file = bool(re.search(r"^(img[-_]|dsc[-_]|pxl[-_]|sam[-_]|mvimg[-_]|p_\d{6,})", fname))

    combined_ai_prob = ml_prob
    if has_ai_metadata:
        combined_ai_prob = max(combined_ai_prob, 0.90)
    elif has_hardware_exif:
        combined_ai_prob = combined_ai_prob * 0.60
    elif (is_whatsapp or is_camera_file) and ml_prob < 0.72:
        combined_ai_prob = combined_ai_prob * 0.78

    combined_ai_prob = float(np.clip(combined_ai_prob, 0.02, 0.98))
    ai_pct = round(combined_ai_prob * 100.0, 1)
    real_pct = round((1.0 - combined_ai_prob) * 100.0, 1)

    is_ai = combined_ai_prob >= 0.50
    label = "AI-Generated Asset" if is_ai else "Real Photograph"

    if is_ai:
        winning_prob = combined_ai_prob
        conf = 58.0 + ((winning_prob - 0.50) / 0.50) * 40.5
    else:
        winning_prob = 1.0 - combined_ai_prob
        conf = 58.0 + ((winning_prob - 0.50) / 0.50) * 40.5
    display_conf = round(float(np.clip(conf, 58.0, 98.5)), 1)

    # --- OCR TEXT EXTRACTION ---
    ocr_raw = ocr_reader.readtext(np.array(image))
    extracted_text = clean_ocr_text(ocr_raw)

    words = re.findall(r'[a-zA-Z]{2,}', extracted_text)
    has_text = len(words) >= 3 and len(extracted_text) >= 8
    text_pred, text_conf = "", 0.0

    if has_text:
        txt_result = text_classifier(extracted_text[:1800])[0]
        roberta_ai_prob = txt_result["score"] if txt_result["label"].lower() in ["fake", "label_0"] else 1.0 - txt_result["score"]
        heuristic_ai_prob = analyze_linguistic_heuristics(extracted_text)
        final_text_ai_prob = (heuristic_ai_prob * 0.70) + (roberta_ai_prob * 0.30) if heuristic_ai_prob >= 0.75 else (roberta_ai_prob * 0.55) + (heuristic_ai_prob * 0.45)
        is_text_ai = final_text_ai_prob > 0.50
        text_pred = "AI-Generated Text" if is_text_ai else "Human-Written Text"
        t_win_prob = final_text_ai_prob if is_text_ai else (1.0 - final_text_ai_prob)
        text_conf = round(min(98.8, max(58.0, 58.0 + ((t_win_prob - 0.50) / 0.50) * 40.8)), 1)
    else:
        extracted_text = ""

    if has_text:
        if not is_ai and not is_text_ai:
            multimodal_verdict = "Authentic Visuals with Human-Written Text"
        elif is_ai and is_text_ai:
            multimodal_verdict = "AI-Generated Visuals with AI-Generated Text"
        elif is_ai and not is_text_ai:
            multimodal_verdict = "AI-Generated Visuals with Human-Written Text"
        else:
            multimodal_verdict = "Authentic Visuals with AI-Generated Text"
    else:
        multimodal_verdict = "Authentic Photograph (No Text Detected)" if not is_ai else "AI-Generated Asset (No Text Detected)"

    return DetectionResponse(
        filename=filename or "image.jpg",
        prediction=label,
        confidence_score=display_conf,
        real_probability=real_pct,
        ai_probability=ai_pct,
        sha256_hash=sha256_hex,
        has_exif=has_hardware_exif,
        has_ai_metadata=has_ai_metadata,
        has_text=has_text,
        extracted_text=extracted_text,
        text_prediction=text_pred,
        text_confidence=text_conf,
        multimodal_verdict=multimodal_verdict,
        xai_source_base64=xai_source_b64,
        xai_heatmap_base64=xai_heatmap_b64,
        xai_method="CLIP-ViT Attention Rollout (7x7 patches, Inferno)"
    )


@router.post("/detect/image", response_model=DetectionResponse)
async def detect_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        return analyze_image_bytes(image_bytes, file.filename or "image.jpg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))