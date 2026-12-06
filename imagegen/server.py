"""Image generation API for the GPU box (AMD Radeon RX 7900 XTX, ROCm).

Serves Z-Image-Turbo behind an OpenAI-compatible endpoint:

    POST /v1/images/generations   {"prompt": "...", "size": "512x512", "n": 1}
    GET  /v1/models
    GET  /health                  (no auth)

Config via environment:
    IMAGEGEN_API_KEY   bearer token required on /v1/* (unset = no auth)
    IMAGEGEN_MODEL     Hugging Face repo id (default Tongyi-MAI/Z-Image-Turbo)
"""

import base64
import glob
import io
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager

import torch
from diffusers import ZImagePipeline
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

MODEL_ID = os.environ.get("IMAGEGEN_MODEL", "Tongyi-MAI/Z-Image-Turbo")
API_KEY = os.environ.get("IMAGEGEN_API_KEY", "")
MAX_SIDE = 2048
MAX_PIXELS = 1536 * 1536  # larger decodes overflow 24 GB

pipe = None
log = logging.getLogger("uvicorn.error")
te_cpu_weights = None
gpu_lock = threading.Lock()


# --- Thermal guard -----------------------------------------------------------
# This card's junction temperature climbs ~30 C within seconds of load and the
# kernel powers the machine off at the critical limit (110 C junction, 108 C
# memory), so generation pauses when it gets close and resumes once it cools.
PAUSE_AT = {"junction": 97, "mem": 96}
RESUME_AT = {"junction": 85, "mem": 90}
MAX_COOLDOWN_S = 240


def _find_hwmon():
    for d in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*"):
        labels = {}
        for lf in glob.glob(d + "/temp*_label"):
            labels[open(lf).read().strip()] = lf.replace("_label", "_input")
        if "junction" in labels and "mem" in labels:
            return labels
    return {}


HWMON = _find_hwmon()


def gpu_temps() -> dict[str, float]:
    return {k: int(open(HWMON[k]).read()) / 1000 for k in PAUSE_AT if k in HWMON}


def wait_until_cool():
    t = gpu_temps()
    if not any(t[k] >= PAUSE_AT[k] for k in t):
        return
    log.warning("GPU hot (%s); pausing to cool", t)
    deadline = time.time() + MAX_COOLDOWN_S
    while any(t[k] > RESUME_AT[k] for k in t):
        if time.time() > deadline:
            raise HTTPException(503, f"GPU too hot to continue safely ({t}); try again shortly")
        time.sleep(2)
        t = gpu_temps()


def cool_between_steps(_pipe, _step, _timestep, kwargs):
    wait_until_cool()
    return kwargs


@asynccontextmanager
async def lifespan(_app):
    load_pipeline()
    yield


app = FastAPI(title="imagegen", version="1.0", lifespan=lifespan)


def load_pipeline():
    """Load the transformer and VAE onto the GPU; keep the text encoder in system RAM.

    All three together take ~19 GB of the 24 GB card, which leaves too little room for
    the VAE decode. Tiled decoding would fit but returns NaN (black) tiles on ROCm, so
    instead the text encoder (7.5 GB) is only on the GPU while it encodes the prompt.
    The VAE runs in float32, decoding the whole image in one pass.
    """
    global pipe, te_cpu_weights
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU visible to PyTorch (is this the ROCm build?)")
    p = ZImagePipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    te_cpu_weights = p.text_encoder.state_dict()
    p.transformer.to("cuda")
    p.vae.to("cuda", torch.float32)
    pipe = p


@torch.no_grad()
def encode(prompt: str):
    te = pipe.text_encoder
    te.to("cuda")
    try:
        embeds, _ = pipe.encode_prompt(prompt, device="cuda", do_classifier_free_guidance=False)
    finally:
        # Point the module back at the RAM copy of the weights (no copy needed).
        te.load_state_dict(te_cpu_weights, assign=True)
        torch.cuda.empty_cache()
    return embeds


def require_key(authorization: str = Header(default="")):
    if not API_KEY:
        return
    token = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    n: int = Field(default=1, ge=1, le=4)
    size: str = "512x512"
    seed: int | None = None
    steps: int = Field(default=9, ge=1, le=50)
    response_format: str = "b64_json"


def parse_size(size: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise HTTPException(400, "size must look like '1024x1024'")
    if w % 16 or h % 16:
        raise HTTPException(400, "width and height must be multiples of 16")
    if not (256 <= w <= MAX_SIDE and 256 <= h <= MAX_SIDE) or w * h > MAX_PIXELS:
        raise HTTPException(400, f"each side must be 256-{MAX_SIDE}px and the image at most 1536x1536 pixels in area")
    return w, h


def generate(req: ImageRequest, width: int, height: int):
    seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
    out = []
    with gpu_lock:
        wait_until_cool()
        embeds = encode(req.prompt)
        for i in range(req.n):
            # ROCm occasionally returns NaN pixels (seen right after startup); the same
            # seed succeeds on a second pass, so retry before giving up.
            for attempt in range(3):
                wait_until_cool()
                gen = torch.Generator("cuda").manual_seed(seed + i)
                pixels = pipe(
                    prompt_embeds=embeds,
                    width=width,
                    height=height,
                    num_inference_steps=req.steps,
                    guidance_scale=0.0,  # Turbo is distilled; CFG must stay off
                    generator=gen,
                    output_type="pt",
                    callback_on_step_end=cool_between_steps,
                ).images
                if torch.isfinite(pixels).all():
                    break
                log.warning("invalid pixels at %dx%d seed %d (attempt %d)", width, height, seed + i, attempt + 1)
            else:
                raise HTTPException(500, "decoder produced invalid pixels; retry")
            image = pipe.image_processor.pt_to_numpy(pixels)
            image = pipe.image_processor.numpy_to_pil(image)[0]
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            out.append(
                {"b64_json": base64.b64encode(buf.getvalue()).decode(), "seed": seed + i}
            )
    return out


@app.post("/v1/images/generations", dependencies=[Depends(require_key)])
async def images_generations(req: ImageRequest):
    if req.response_format != "b64_json":
        raise HTTPException(400, "only response_format='b64_json' is supported")
    width, height = parse_size(req.size)
    t0 = time.time()
    try:
        data = await run_in_threadpool(generate, req, width, height)
    except torch.OutOfMemoryError:
        raise HTTPException(507, "GPU out of memory; try a smaller size")
    finally:
        torch.cuda.empty_cache()
    return {"created": int(t0), "data": data, "elapsed_s": round(time.time() - t0, 2)}


@app.get("/v1/models", dependencies=[Depends(require_key)])
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@app.get("/health")
def health():
    ok = pipe is not None
    info = {"status": "ok" if ok else "loading", "model": MODEL_ID}
    if ok:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_used_gb"] = round(torch.cuda.memory_allocated(0) / 2**30, 2)
        info["temps_c"] = gpu_temps()
        info["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 2)
    return info
