#!/usr/bin/env python3
"""Build a matched three-class set from personal photos: real, ai_edited, ai_generated.

Why: the model's real class is too narrow (native COCO photos separate from fakes at
AUROC 0.933, phone photos at 0.797). Adding phone photos only to the real class would
teach "phone photo means real". So every photo here appears in all three classes:

  real          the photo, squashed to 512x512 and saved as JPEG q90 (exactly what
                convert_opensdi.py does to the training data, so no format shortcut)
  ai_edited     SD 1.5 inpainting of a random blob covering 5 to 35 percent of the
                photo, composited into the original so everything outside the feathered
                mask is untouched, with the mask saved (the mask head trains on it). The
                edit and its original share a file stem, like OpenSDI's twins
  ai_generated  the same model with the whole image masked and strength 0.9, so the
                layout survives but every pixel is synthesised

Caveats that matter for what this can claim: one old generator (SD 1.5), crude
prompts from a fixed list instead of captions, and random blob masks instead of
object masks. It removes the "source decides the label" shortcut for this source;
it does not teach newer generators on phone photos.

Run with the separate generation env, not venv-linux:
  ~/venvs/gen/bin/python tools/make_matched_fakes.py --src <dir of jpgs> --n 1200
Resumes: an existing triple is skipped.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

PROMPTS = ["a vase of flowers", "a small dog", "a red car", "a wooden chair", "a person standing",
           "a cat sitting", "a bunch of bananas", "a glass of water", "a potted plant", "a bicycle",
           "a laptop on a table", "a bird", "a stack of books", "a lamp", "a backpack",
           "a cup of coffee", "a tree", "a street sign", "a window", "a basket of fruit",
           "a teddy bear", "a clock on the wall", "a bottle", "a painting", "a rug",
           "a child playing", "a boat", "a horse", "a pizza", "a umbrella"]
FULL_PROMPTS = ["a photo", "a photograph of a scene", "a candid photo taken with a phone",
                "a photo of people and objects", "a snapshot"]
SIZE = 512


def blob_mask(rng, lo=0.05, hi=0.35):
    """A smooth random region covering lo..hi of the image, as an L image (255 = edit)."""
    target = rng.uniform(lo, hi) * SIZE * SIZE
    cx, cy = rng.uniform(0.25, 0.75) * SIZE, rng.uniform(0.25, 0.75) * SIZE
    r0 = (target / np.pi) ** 0.5
    pts = []
    k = 14
    for i in range(k):
        a = 2 * np.pi * i / k
        r = r0 * rng.uniform(0.65, 1.35)
        pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    m = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    m = m.filter(ImageFilter.GaussianBlur(6)).point(lambda v: 255 if v > 127 else 0)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="folder of source photos (JPEG)")
    ap.add_argument("--out", default="data_sources/phone_matched")
    ap.add_argument("--n", type=int, default=0, help="stop after this many triples (0 = all)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-inpainting")
    a = ap.parse_args()

    import torch
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        a.model, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
        requires_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()

    for d in ("real", "ai_edited", "ai_generated", "masks"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    names = sorted(f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".jpeg")))
    rng = random.Random(a.seed)
    done = t0 = 0
    t0 = time.time()
    log = open(os.path.join(a.out, "progress.log"), "a")
    for idx, n in enumerate(names):
        if a.n and done >= a.n:
            break
        stem = "ph_" + os.path.splitext(n)[0].replace(" ", "_")
        paths = {c: os.path.join(a.out, c, stem + ".jpg") for c in ("real", "ai_edited", "ai_generated")}
        if all(os.path.exists(p) for p in paths.values()):
            done += 1
            continue
        try:
            im = ImageOps.exif_transpose(Image.open(os.path.join(a.src, n))).convert("RGB")
        except Exception as e:
            print(f"skip {n}: {e}", flush=True)
            continue
        im = im.resize((SIZE, SIZE), Image.LANCZOS)
        g = torch.Generator("cuda").manual_seed(a.seed * 100003 + idx)
        mask = blob_mask(rng)
        edited = pipe(prompt=rng.choice(PROMPTS), image=im, mask_image=mask, num_inference_steps=a.steps,
                      guidance_scale=7.5, generator=g, height=SIZE, width=SIZE).images[0]
        # Composite the edit into the original. The pipeline re-synthesises the whole image
        # through the VAE, which smooths phone-photo texture everywhere (measured: 7.5 to 8.2 of
        # 255 outside the mask, against about 2.5 in OpenSDI), and a model could learn "smooth
        # means fake" from that, which is the failure this set exists to fix. Keeping every pixel
        # outside the (feathered) mask identical makes the edit local, as in a real editor.
        soft = mask.filter(ImageFilter.GaussianBlur(4))
        edited = Image.composite(edited, im, soft)
        full = Image.new("L", (SIZE, SIZE), 255)
        gen = pipe(prompt=rng.choice(FULL_PROMPTS), image=im, mask_image=full, num_inference_steps=a.steps,
                   guidance_scale=7.5, strength=0.9, generator=g, height=SIZE, width=SIZE).images[0]
        outside = np.asarray(soft) == 0
        diff = float(np.abs(np.asarray(edited, np.int16) - np.asarray(im, np.int16))[outside].mean())
        im.save(paths["real"], "JPEG", quality=90, optimize=True)
        edited.save(paths["ai_edited"], "JPEG", quality=90, optimize=True)
        gen.save(paths["ai_generated"], "JPEG", quality=90, optimize=True)
        mask.save(os.path.join(a.out, "masks", stem + ".png"), optimize=True)
        done += 1
        log.write(f"{done} {time.time() - t0:.1f} {stem} outside_diff {diff:.2f} mask {np.asarray(mask).mean() / 255:.3f}\n")
        log.flush()
    print(f"done {done} triples in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
