import os
import socket

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Import your routers
from Backend.image_detector import router as image_router
from Backend.text_detector import router as text_router
from Backend.liveness_detector import router as liveness_router
from Backend.url_verifier import router as url_verifier_router

app = FastAPI(title="VeritasAI Forensic API")

app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Connect the endpoints
app.include_router(image_router)
app.include_router(text_router)
app.include_router(liveness_router)
app.include_router(url_verifier_router)


@app.get("/health")
async def health():
    compute = (
        f"GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else f"CPU: {torch.get_num_threads()}T ACTIVE"
    )
    return {"status": "ok", "compute": compute, "pipeline": "MULTIMODAL"}


@app.get("/network-info")
async def network_info():
    """Returns the machine's local Wi-Fi IPv4 URL so a mobile phone on the same network can open the app."""
    lan_ip = "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
    except Exception:
        try:
            lan_ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            pass
    return {"lan_ip": lan_ip, "mobile_url": f"http://{lan_ip}:8000"}


@app.get("/manifest.webmanifest")
async def serve_manifest():
    return FileResponse("static/manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw():
    return FileResponse("static/sw.js", media_type="application/javascript")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()