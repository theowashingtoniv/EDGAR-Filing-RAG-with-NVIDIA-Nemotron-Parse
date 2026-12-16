"""Run NVIDIA Nemotron Parse (2.0, or 3.5 with --env MODEL=nvidia/Nemotron-3.5-Parse) with vLLM on a Colab GPU and parse page images.

Runs ON the Colab runtime, sent there with the Colab CLI (it reads this file locally and runs it
in the remote kernel). Pick the step with --env PHASE=...:

    colab new -s parse --gpu T4
    colab exec -s parse --timeout 0 --env PHASE=setup -f scripts/colab_parse.py   # install vLLM, start server
    colab exec -s parse --timeout 0 --env PHASE=wait  -f scripts/colab_parse.py   # wait until it answers
    colab upload -s parse pages.zip /content/pages.zip                            # page PNGs, unzipped by parse
    colab exec -s parse --timeout 0 --env PHASE=parse --env IN=/content/pages/300dpi \
        --env OUT=/content/out/300dpi-seq --env CONCURRENCY=1 -f scripts/colab_parse.py
    colab download -s parse /content/out.zip ./out.zip   # PHASE=zip makes it
    colab stop -s parse

Each page becomes OUT/<image name>.json shaped like the repo's cached pages:
{"content": str, "finish_reason": str, "usage": {...}}, plus OUT/timings.json.
"""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Two models: Parse 2.0 (vLLM 0.20-0.26) and Nemotron 3.5 Parse (the hosted service's model, vLLM 0.33+).
MODEL = os.environ.get("MODEL", "nvidia/NVIDIA-Nemotron-Parse-2.0")
IS_35 = "3.5" in MODEL
VLLM_VERSION = os.environ.get("VLLM_VERSION", "0.35.0" if IS_35 else "0.26.0")
PORT = 8000
BASE = f"http://localhost:{PORT}"
PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown>" + \
    ("<predict_text_in_pic>" if IS_35 else "<predict_no_text_in_pic>")  # each model card's default
WORK = Path("/content")
LOG = WORK / "vllm.log"


def setup():
    """Install vLLM, fetch the model's tied-output-head patch, start `vllm serve` in the background."""
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"], check=False)
    # From a CLI-driven kernel, the Hub's Colab-secret lookup times out and the Xet transfer stalls at 0 bytes:
    # skip both and use plain HTTPS downloads (the model is public).
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    installer = ["uv", "pip", "install", "--system"] if subprocess.run(["which", "uv"], capture_output=True).returncode == 0 \
        else [sys.executable, "-m", "pip", "install"]
    t = time.time()
    subprocess.run(installer + [f"vllm=={VLLM_VERSION}", "openai"], check=True)
    print(f"[setup] vLLM installed in {time.time() - t:.0f}s", flush=True)

    from huggingface_hub import hf_hub_download, snapshot_download
    t = time.time()
    local = snapshot_download(MODEL)
    print(f"[setup] model downloaded in {time.time() - t:.0f}s", flush=True)

    env = dict(os.environ)
    extra = []
    if IS_35:
        # SPEC=dflash turns on the bundled DFlash2 drafter (speculative decoding); default is plain decoding.
        if os.environ.get("SPEC") == "dflash":
            extra = ["--speculative-config", json.dumps({"method": "dflash", "model": f"{local}/dflash2",
                                                         "num_speculative_tokens": 32})]
    else:
        patch = hf_hub_download(MODEL, "vllm_tied_patch/sitecustomize.py")  # tied output head, per model card
        env["PYTHONPATH"] = str(Path(patch).parent) + os.pathsep + env.get("PYTHONPATH", "")
    # The T4 (Turing) has no bfloat16, so float16. VLLM_EXTRA adds flags such as --attention-backend=TRITON_ATTN.
    cmd = ["vllm", "serve", MODEL, "--dtype", os.environ.get("DTYPE", "float16"),
           "--max-num-seqs", "8", "--limit-mm-per-prompt", '{"image": 1}',
           "--trust-remote-code", "--port", str(PORT)] + extra + os.environ.get("VLLM_EXTRA", "").split()
    print("[setup] starting:", " ".join(cmd), flush=True)
    with LOG.open("w") as log:
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    (WORK / "vllm.started").write_text(str(time.time()))


def wait(limit=900):
    """Poll the server's health check, printing progress, until it answers or the log shows a crash."""
    started = float((WORK / "vllm.started").read_text())
    while time.time() - started < limit:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if r.status == 200:
                    print(f"[wait] server ready {time.time() - started:.0f}s after start", flush=True)
                    return
        except Exception:
            pass
        tail = LOG.read_text(errors="replace").splitlines()[-3:] if LOG.exists() else []
        if any("Traceback" in line or "Error" in line for line in tail) and \
                subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True).returncode != 0:
            print("\n".join(LOG.read_text(errors="replace").splitlines()[-60:]))
            raise SystemExit("[wait] vLLM exited; log tail above")
        print(f"[wait] {time.time() - started:.0f}s: {tail[-1][:160] if tail else ''}", flush=True)
        time.sleep(15)
    raise SystemExit("[wait] server not ready in time; see /content/vllm.log")


def parse_one(image):
    """One page image -> (dict in the repo's cached-page shape, seconds)."""
    from openai import OpenAI
    client = OpenAI(base_url=BASE + "/v1", api_key="EMPTY", timeout=600)
    url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    t = time.time()
    resp = client.chat.completions.create(
        model=MODEL, max_tokens=8192, temperature=0.0,
        messages=[{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                               {"type": "image_url", "image_url": {"url": url}}]}],
        extra_body={"repetition_penalty": 1.1, "top_k": 1, "skip_special_tokens": False},
    )
    seconds = time.time() - t
    choice = resp.choices[0]
    content = (choice.message.content or "").removesuffix("</s>").rstrip()
    usage = {"output_tokens": resp.usage.completion_tokens, "input_tokens": resp.usage.prompt_tokens}
    return {"content": content, "finish_reason": choice.finish_reason, "usage": usage}, seconds


def parse():
    """Parse every PNG in IN with CONCURRENCY requests in flight; write one JSON per page and timings.json."""
    if Path("/content/pages.zip").exists() and not Path("/content/pages").exists():
        subprocess.run(["unzip", "-q", "/content/pages.zip", "-d", "/content/pages"], check=True)
    src, out = Path(os.environ["IN"]), Path(os.environ["OUT"])
    concurrency = int(os.environ.get("CONCURRENCY", "1"))
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(src.glob("*.png"))
    parse_one(images[0])  # warm-up, not timed: first request compiles kernels

    def job(image):
        result, seconds = parse_one(image)
        (out / (image.stem + ".json")).write_text(json.dumps(result, indent=2))
        print(f"[parse] {image.name}: {seconds:.2f}s, {result['usage']['output_tokens']} tokens, "
              f"{result['finish_reason']}", flush=True)
        return image.name, seconds, result["usage"]["output_tokens"]

    t = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(job, images))
    wall = time.time() - t
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    timings = {"gpu": gpu, "concurrency": concurrency, "pages": len(images), "wall_seconds": wall,
               "seconds_per_page": wall / len(images),
               "per_page": [{"image": n, "seconds": s, "output_tokens": k} for n, s, k in rows]}
    (out / "timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[parse] {len(images)} pages, concurrency {concurrency}: {wall:.1f}s wall, "
          f"{wall / len(images):.2f}s per page", flush=True)


def stop():
    """Stop any running vLLM server so another model can take the GPU."""
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)
    for _ in range(30):
        if subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True).returncode != 0:
            break
        time.sleep(2)
    print("[stop] vLLM stopped", flush=True)


def zip_out():
    subprocess.run(["bash", "-c", "cd /content && rm -f out.zip && zip -qr out.zip out vllm.log"], check=True)
    print("[zip] /content/out.zip", flush=True)


PHASES = {"setup": setup, "wait": wait, "parse": parse, "stop": stop, "zip": zip_out}

if __name__ == "__main__":
    PHASES[os.environ.get("PHASE", "")]()
