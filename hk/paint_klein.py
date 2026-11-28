#!/usr/bin/env python3
"""Neighbour-aware context-infill painter using FLUX.2-klein-9B + PixelArt_Redmond LoRA.

Ports Statecraft-Labs/isometric-cities `source/context_infill.py` (MIT) to CUDA
`diffusers.Flux2KleinPipeline`, pre-computing `prompt_embeds` once so the text
encoder is unloaded before the multi-window painting loop.
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from scipy.ndimage import distance_transform_edt

Image.MAX_IMAGE_PIXELS = None
WINDOW = 1024
FEATHER = 128
TRIGGER = "Pixel Art, PixArFK."


def starts(length):
    if length < WINDOW:
        raise ValueError(f"Each side must be >= {WINDOW}px, got {length}")
    count = -(-(length - WINDOW) // 800) + 1 if length > WINDOW else 1
    return [round(i * (length - WINDOW) / max(count - 1, 1)) for i in range(count)]


def composite(canvas, done, raw, x, y, inset=32):
    """Float32/EDT feather from Statecraft-Labs/isometric-cities, with a small
    interior inset so the blend completes inside the already-painted overlap
    band rather than sitting directly on the painted/raw conditioning edge."""
    covered = done[y:y + WINDOW, x:x + WINDOW]
    alpha = np.ones((WINDOW, WINDOW), np.float32)
    if covered.any():
        if covered.all():
            alpha[:] = 0.0
        else:
            distance = distance_transform_edt(covered)
            alpha = np.where(
                covered,
                np.clip(1.0 - np.maximum(0.0, distance - inset) / FEATHER, 0.0, 1.0),
                1.0,
            ).astype(np.float32)
    current = canvas[y:y + WINDOW, x:x + WINDOW].astype(np.float32)
    canvas[y:y + WINDOW, x:x + WINDOW] = np.clip(
        current * (1.0 - alpha[..., None]) + raw.astype(np.float32) * alpha[..., None] + 0.5,
        0, 255,
    ).astype(np.uint8)
    done[y:y + WINDOW, x:x + WINDOW] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", default="/content/models/flux2-klein-9b")
    ap.add_argument("--lora-dir", default="/content/models/loras/pixelart-redmond")
    ap.add_argument("--lora-weight", default="[FLUX.2.Klein]PixelArt_Redmond.safetensors")
    ap.add_argument("--lora-scale", type=float, default=0.7)
    ap.add_argument("--caption", default="/content/hk/caption.txt")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=4601)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.makedirs(args.work, exist_ok=True)

    src_im = Image.open(args.plate).convert("RGB")
    W, H = src_im.size
    xs, ys = starts(W), starts(H)
    windows = [(x, y) for y in ys for x in xs]
    print(f"Plate {W}x{H} -> {len(xs)}x{len(ys)} = {len(windows)} windows (xs={xs}, ys={ys})", flush=True)

    caption = open(args.caption).read().strip()
    prompt = caption if caption.startswith(TRIGGER) else f"{TRIGGER} {caption}"

    canvas = np.array(src_im)
    done = np.zeros((H, W), dtype=bool)
    win_dir = os.path.join(args.work, "windows")
    os.makedirs(win_dir, exist_ok=True)

    # Restore any completed windows when resuming
    todo = []
    for idx, (x, y) in enumerate(windows):
        wp = os.path.join(win_dir, f"{idx:04d}_{x}_{y}.png")
        if args.resume and os.path.exists(wp):
            raw = np.array(Image.open(wp).convert("RGB"))
            composite(canvas, done, raw, x, y)
        else:
            todo.append((idx, x, y))

    if not todo:
        print("All windows already completed!", flush=True)
        Image.fromarray(canvas).save(args.out)
        return

    print(f"Loading FLUX.2-klein-9B + PixelArt_Redmond (scale={args.lora_scale})...", flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(args.model, dtype=torch.bfloat16)
    pipe.load_lora_weights(args.lora_dir, weight_name=args.lora_weight)
    pipe.fuse_lora(lora_scale=args.lora_scale)

    # Encode the fixed prompt ONCE on GPU, then free the text encoder so only transformer + VAE run!
    print("Pre-computing prompt_embeds once...", flush=True)
    pipe.text_encoder.to("cuda")
    with torch.inference_mode():
        enc = pipe.encode_prompt(prompt=prompt, device="cuda")
        prompt_embeds = enc[0] if isinstance(enc, tuple) else enc
        prompt_embeds = prompt_embeds.to("cuda", dtype=torch.bfloat16)
    pipe.text_encoder.to("cpu")
    del pipe.text_encoder
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()

    # Keep transformer + VAE resident on GPU when VRAM permits (~2x faster than CPU offload)
    try:
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        print(f"Resident on CUDA ({torch.cuda.memory_allocated() / 2**30:.1f} GB allocated)", flush=True)
    except torch.cuda.OutOfMemoryError:
        pipe.transformer.to("cpu")
        pipe.vae.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()
        print("Fallback to model_cpu_offload", flush=True)
    print(f"Starting {len(todo)}/{len(windows)} windows...", flush=True)

    t0 = time.time()
    for k, (idx, x, y) in enumerate(todo):
        ts = time.time()
        crop = Image.fromarray(canvas[y:y + WINDOW, x:x + WINDOW])
        with torch.inference_mode():
            out = pipe(
                image=crop,
                prompt_embeds=prompt_embeds,
                width=WINDOW,
                height=WINDOW,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=torch.Generator("cpu").manual_seed(args.seed + idx),
            ).images[0]
        raw = np.array(out.convert("RGB"))
        wp = os.path.join(win_dir, f"{idx:04d}_{x}_{y}.png")
        out.save(wp)
        composite(canvas, done, raw, x, y)
        dt = time.time() - ts
        per = (time.time() - t0) / (k + 1)
        eta = per * (len(todo) - k - 1) / 60
        print(f"  window {k + 1}/{len(todo)} (idx={idx} at {x},{y})  {dt:.1f}s  eta {eta:.1f} min", flush=True)

    Image.fromarray(canvas).save(args.out)
    print(f"Wrote {args.out} ({W}x{H}) in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
