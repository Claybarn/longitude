"""Client for the image generation API on the GPU box (see imagegen/server.py).

Reads IMAGEGEN_URL, IMAGEGEN_API_KEY and IMAGEGEN_SIZE (default 512x512) from the environment or from a .env
file at the repo root.
"""
import base64, csv, json, os, random, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SEED = 0
LOCAL_LABEL = "Z-Image-Turbo (local GPU)"
OPENAI_MODEL = "gpt-image-2.6-sunburst"


def load_prompts(path, seed: int = SAMPLE_SEED) -> list[dict]:
    """Prompts in a fixed random order, so the first N are a reproducible random sample of the file.

    Each prompt keeps its CSV row number as its key; only the order is shuffled. The review app and
    generate_all.py both use this order, so the prompts that get images first are the ones reviewed first.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{"key": f"{i:04d}", "idx": i, "prompt": r["Prompt Text"].strip()} for i, r in enumerate(csv.DictReader(f), 1) if r["Prompt Text"].strip()]
    random.Random(seed).shuffle(rows)
    return rows


def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())


def generate(prompt: str, outdir: Path, n: int = 1, size: str = "", timeout: int = 600) -> list[str]:
    """Generate n images for the prompt, save them as <seed>.png in outdir, and return the file names."""
    url = os.environ.get("IMAGEGEN_URL", "").rstrip("/")
    size = size or os.environ.get("IMAGEGEN_SIZE", "512x512")
    if not url: raise RuntimeError("IMAGEGEN_URL is not set (put it in .env at the repo root)")
    req = urllib.request.Request(url + "/v1/images/generations", data=json.dumps({"prompt": prompt, "n": n, "size": size}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("IMAGEGEN_API_KEY", "")})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res: body = json.load(res)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"image API returned {e.code}: {e.read().decode(errors='replace')[:300]}")
    except OSError as e:
        raise RuntimeError(f"image API unreachable at {url} ({e}); is the GPU box on?")
    outdir.mkdir(parents=True, exist_ok=True); names = []
    for d in body["data"]:
        name = f'{d["seed"]}.png'; (outdir / name).write_bytes(base64.b64decode(d["b64_json"])); names.append(name)
    return names


def generate_openai(prompt: str, outdir: Path, n: int = 1, model: str = OPENAI_MODEL, size: str = "1024x1024", quality: str = "high", timeout: int = 900) -> list[str]:
    """Generate n images with an OpenAI image model and save them in outdir/<model>/. The key is read from
    OPENAI_API_KEY or the openai_key file at the repo root."""
    key = os.environ.get("OPENAI_API_KEY") or (ROOT / "openai_key").read_text().strip()
    req = urllib.request.Request("https://api.openai.com/v1/images/generations", data=json.dumps({"model": model, "prompt": prompt, "n": n, "size": size, "quality": quality}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res: body = json.load(res)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenAI returned {e.code}: {e.read().decode(errors='replace')[:300]}")
    except OSError as e:
        raise RuntimeError(f"OpenAI unreachable ({e})")
    d = outdir / model; d.mkdir(parents=True, exist_ok=True); have = len(list(d.glob("*.png"))); names = []
    for i, x in enumerate(body["data"], have + 1):
        name = f"{i:02d}.png"; (d / name).write_bytes(base64.b64decode(x["b64_json"])); names.append(f"{model}/{name}")
    return names
