"""FITQKM Remote CatVTON GPU Worker for Kaggle Notebooks (Zero extra web framework dependencies).

Runs ONLY `CatVTONEngine.synthesize()` on Kaggle's free NVIDIA GPU (T4 / P100) while your local
Windows PC runs 100% of the native PySide6 Dark Studio UI, FaceID Webcam Capture, Manual Editors,
A/B Sync Zoom, and all DIP preprocessing/postprocessing.

Quick usage on Kaggle Notebook (GPU T4 x2, Internet ON):
    !git clone https://github.com/khoalkopwk-ship-it/FITQKM.git /kaggle/working/FITQKM
    %cd /kaggle/working/FITQKM
    !pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
    !python kaggle_catvton_server.py --download-weights --tunnel cloudflare
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.warping.catvton_engine import (
    CATVTON_DIR,
    catvton_available,
    catvton_engine,
    decode_mask_png_b64,
    decode_rgb_png_b64,
    encode_rgb_png_b64,
)


def download_catvton_weights_if_missing():
    """Download only the required CatVTON weights (~3.8 GB) from Hugging Face if not present."""
    if catvton_available():
        print("[FITQKM] Trọng số CatVTON đã sẵn sàng tại:", CATVTON_DIR, flush=True)
        return
    from huggingface_hub import snapshot_download

    CATVTON_DIR.mkdir(parents=True, exist_ok=True)
    print("[FITQKM] 1/3 Đang tải SD 1.5 Inpainting (unet, vae, scheduler)...", flush=True)
    snapshot_download(
        repo_id="booksforcharlie/stable-diffusion-inpainting",
        local_dir=str(CATVTON_DIR / "sd15_inpainting"),
        allow_patterns=["unet/*", "vae/*", "scheduler/*"],
    )
    print("[FITQKM] 2/3 Đang tải stabilityai/sd-vae-ft-mse...", flush=True)
    snapshot_download(
        repo_id="stabilityai/sd-vae-ft-mse",
        local_dir=str(CATVTON_DIR / "sd_vae_ft_mse"),
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    print("[FITQKM] 3/3 Đang tải zhengchong/CatVTON mix-48k-1024 attention...", flush=True)
    snapshot_download(
        repo_id="zhengchong/CatVTON",
        local_dir=str(CATVTON_DIR / "mix_48k_1024"),
        allow_patterns=["mix-48k-1024/attention/*"],
    )
    if not catvton_available():
        raise RuntimeError(f"Tải trọng số CatVTON chưa đầy đủ tại {CATVTON_DIR}")
    print("[FITQKM] Đã tải đủ trọng số CatVTON!", flush=True)


def _gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "gpu": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            }
    except Exception:
        pass
    return {"cuda": False, "gpu": "CPU", "vram_gb": 0.0}


class _CatVTONHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"[Worker {self.address_string()}] " + (fmt % args), flush=True)

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/health"):
            info = _gpu_info()
            self._send_json(200, {
                "status": "ok",
                "service": "fitqkm-catvton-worker",
                "engine": "catvton_mix48k_1024",
                "loaded": bool(catvton_engine.loaded),
                "catvton_available": bool(catvton_available()),
                **info,
            })
            return
        self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self):
        if self.path.rstrip("/") != "/synthesize":
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 64 * 1024 * 1024:
                self._send_json(400, {"error": f"Invalid Content-Length: {length}"})
                return
            body = self.rfile.read(length)
            req = json.loads(body.decode("utf-8"))

            person_rgb = decode_rgb_png_b64(req["person_png_b64"])
            product_rgb = decode_rgb_png_b64(req["product_png_b64"])
            product_mask = decode_mask_png_b64(req["product_mask_b64"])
            agnostic_mask = decode_mask_png_b64(req["agnostic_mask_b64"])
            protected_mask = decode_mask_png_b64(req["protected_mask_b64"])
            upper_roi = tuple(req["upper_roi"]) if req.get("upper_roi") is not None else None

            res = catvton_engine.synthesize(
                person_rgb=person_rgb,
                product_rgb=product_rgb,
                product_mask=product_mask,
                agnostic_mask=agnostic_mask,
                protected_mask=protected_mask,
                upper_roi=upper_roi,
                quality=req.get("quality", "fast"),
                num_inference_steps=req.get("num_inference_steps"),
                guidance_scale=req.get("guidance_scale"),
                seed=int(req.get("seed", 42)),
            )
            meta = dict(res["meta"])
            meta.update(_gpu_info())
            self._send_json(200, {
                "final_rgb_b64": encode_rgb_png_b64(res["final_rgb"]),
                "raw_catvton_rgb_b64": encode_rgb_png_b64(res["raw_catvton_rgb"]),
                "meta": meta,
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})


def _ensure_cloudflared() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    dst = Path("/tmp/cloudflared")
    if not dst.is_file():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        print("[FITQKM] Đang tải cloudflared-linux-amd64 (miễn phí, không cần tài khoản)...", flush=True)
        urllib.request.urlretrieve(url, str(dst))
        dst.chmod(dst.stat().st_mode | stat.S_IEXEC)
    return str(dst)


def _start_cloudflare_tunnel(port: int):
    binary = _ensure_cloudflared()
    proc = subprocess.Popen(
        [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pattern = re.compile(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")

    def _watch():
        assert proc.stdout is not None
        announced = False
        for line in proc.stdout:
            m = pattern.search(line)
            if m and not announced:
                announced = True
                url = m.group(1)
                print("\n" + "=" * 72, flush=True)
                print("  FITQKM KAGGLE GPU CATVTON WORKER ĐÃ SẴN SÀNG!", flush=True)
                print(f"  Dán URL này vào ô 'Kaggle GPU Worker' trên app FITQKM Windows:", flush=True)
                print(f"  >>>  {url}  <<<", flush=True)
                print("=" * 72 + "\n", flush=True)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return proc


def main():
    p = argparse.ArgumentParser(description="FITQKM Remote CatVTON GPU Worker (Kaggle / Colab / Linux GPU)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--download-weights", action="store_true", help="Tự động tải trọng số CatVTON nếu chưa có")
    p.add_argument("--no-preload", action="store_true", help="Không nạp sẵn model lên GPU khi khởi động")
    p.add_argument("--tunnel", choices=["cloudflare", "none"], default="cloudflare", help="Mở public HTTPS tunnel miễn phí")
    args = p.parse_args()

    if args.download_weights:
        download_catvton_weights_if_missing()

    if not catvton_available():
        raise SystemExit(
            f"Thiếu trọng số CatVTON tại {CATVTON_DIR}. "
            "Chạy lại với cờ --download-weights hoặc gắn Kaggle Dataset vào models/pretrained/catvton."
        )

    info = _gpu_info()
    print(f"[FITQKM] Thiết bị: {info['gpu']} (CUDA={info['cuda']}, VRAM={info['vram_gb']} GB)", flush=True)

    if not args.no_preload:
        t0 = time.perf_counter()
        print("[FITQKM] Đang nạp sẵn CatVTON (mix-48k-1024 + sd-vae-ft-mse) lên GPU...", flush=True)
        catvton_engine.load()
        print(f"[FITQKM] Nạp sẵn CatVTON thành công ({time.perf_counter() - t0:.1f}s)!", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), _CatVTONHandler)
    print(f"[FITQKM] Đang lắng nghe tại http://{args.host}:{args.port} (/health, /synthesize)", flush=True)

    tunnel_proc = None
    if args.tunnel == "cloudflare":
        tunnel_proc = _start_cloudflare_tunnel(args.port)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FITQKM] Đang dừng Kaggle CatVTON Worker...", flush=True)
    finally:
        server.server_close()
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
