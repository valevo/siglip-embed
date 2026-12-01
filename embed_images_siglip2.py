#!/usr/bin/env python
"""Embed all images in /mnt/TTP/images1 and /mnt/TTP/images2 with SigLIP2.

Model (--model):
  google/siglip2-so400m-patch16-naflex (default): NaFlex keeps each image's aspect ratio
      and resizes it to fit --max-patches 16x16 patches (default 1024, the most it was
      trained with). A typical 1.39:1 photo is seen at ~590x430 px, so one view gives
      roughly the detail of the full image + 2 crops with the fixed-size model.
  google/siglip2-so400m-patch14-384: the fixed-resolution model; every view is squashed
      to 384x384. Use it with --views halves.

Per image, several views can be embedded (--views):
  full   (default, 1 view): full image only
  halves (3 views): full image + two overlapping crops along the long side,
                 each 60% of the long side (catches most small elements at ~3x the cost)
  grid   (5 views): full image + 2 x 2 overlapping tiles, each 60% of width and height
                 (best recall for very small elements, ~5x the cost)
View 0 is always the full image. At scoring time the per-tag score can be taken over the
full image only, or as the max over all views (higher recall for small elements).

- EXIF orientation is applied, so rotated photos are embedded upright.
- Embeddings are L2-normalised and stored as float16 in shards:
      <output_dir>/shard_00000.npz  with  names: (n,)  emb: (n, n_views, dim)
  plus the model, views and max_patches used, so the scoring script picks the matching
  text encoder. Load them with load_embeddings() below (or score_scene_tags_siglip2.py).
- Resumable: shards are written atomically and images already in a shard are skipped.
  An interruption loses at most the shard in progress. Resuming with other settings
  (model, views, max_patches) than the existing shards is refused.
- Images listed in --skip-file (default skip_images.csv next to this script) are not embedded.
- Unreadable images are skipped and listed in <output_dir>/errors.txt.

Usage:
    python embed_images_siglip2.py
    python embed_images_siglip2.py --batch-size 16      # if the GPU runs out of memory
    python embed_images_siglip2.py --model google/siglip2-so400m-patch14-384 --views halves \\
        --output-dir siglip2_embeddings_384             # previous setup
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

DEFAULT_DIRS = ["/mnt/TTP/images1", "/mnt/TTP/images2"]
DEFAULT_MODEL = "google/siglip2-so400m-patch16-naflex"
DEFAULT_SKIP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skip_images.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(dirs):
    paths = []
    for d in dirs:
        with os.scandir(d) as it:
            for e in it:
                if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                    paths.append(e.path)
    paths.sort()
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) != len(names):
        sys.exit("Duplicate filenames across folders - filenames can't be used as a unique index.")
    return paths


def read_skip_list(path):
    """Filenames to skip: first column of a CSV, one per row; a 'filename' header is ignored."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        names = {row[0].strip() for row in csv.reader(f) if row and row[0].strip()}
    names.discard("filename")
    return names


def load_embeddings(output_dir):
    """Return (names, emb) with emb of shape (n_images, n_views, dim), float16."""
    shards = sorted(glob.glob(os.path.join(output_dir, "shard_*.npz")))
    if not shards:
        return np.array([], dtype=str), None
    names, embs = [], []
    for s in shards:
        with np.load(s) as z:
            names.append(z["names"])
            embs.append(z["emb"])
    return np.concatenate(names), np.concatenate(embs)


def shard_settings(path):
    """Settings stored in a shard (model, views, max_patches); empty for old shards."""
    with np.load(path) as z:
        return {k: z[k].item() for k in ("model", "views", "max_patches") if k in z}


def done_names(output_dir):
    done = set()
    for s in glob.glob(os.path.join(output_dir, "shard_*.npz")):
        with np.load(s) as z:
            done.update(z["names"].tolist())
    return done


N_VIEWS = {"full": 1, "halves": 3, "grid": 5}


def views(img, mode, tile_frac):
    """Full image first, then the crops for the chosen mode."""
    out = [img]
    w, h = img.size
    if mode == "halves":
        if w >= h:
            L = round(w * tile_frac)
            out += [img.crop((0, 0, L, h)), img.crop((w - L, 0, w, h))]
        else:
            L = round(h * tile_frac)
            out += [img.crop((0, 0, w, L)), img.crop((0, h - L, w, h))]
    elif mode == "grid":
        grid = 2
        tw, th = round(w * tile_frac), round(h * tile_frac)
        steps = [i / (grid - 1) if grid > 1 else 0.5 for i in range(grid)]
        for fy in steps:
            for fx in steps:
                x0, y0 = round(fx * (w - tw)), round(fy * (h - th))
                out.append(img.crop((x0, y0, x0 + tw, y0 + th)))
    return out


class ImageDataset(Dataset):
    def __init__(self, paths, processor, mode, tile_frac, proc_kwargs):
        self.paths, self.processor = paths, processor
        self.mode, self.tile_frac = mode, tile_frac
        self.proc_kwargs = proc_kwargs

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
            inputs = self.processor(images=views(img, self.mode, self.tile_frac),
                                    return_tensors="pt", **self.proc_kwargs)
            # fixed-size model: pixel_values (n_views, 3, H, W)
            # NaFlex: pixel_values (n_views, max_patches, 3*16*16) + pixel_attention_mask
            #         (n_views, max_patches) + spatial_shapes (n_views, 2); padded to
            #         max_patches, so images of any shape stack into one batch.
            return os.path.basename(path), dict(inputs)
        except Exception as e:  # corrupt / unreadable file
            return os.path.basename(path), str(e)


def collate(batch):
    names, inputs, errors = [], [], []
    for name, x in batch:
        if isinstance(x, str):
            errors.append((name, x))
        else:
            names.append(name)
            inputs.append(x)
    # each value: (B, n_views, ...)
    stacked = {k: torch.stack([x[k] for x in inputs]) for k in inputs[0]} if inputs else None
    return names, stacked, errors


@torch.inference_mode()
def embed(model, inputs):
    out = model.get_image_features(**inputs)
    if not torch.is_tensor(out):  # newer transformers may return a ModelOutput
        out = out.pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)


def save_shard(output_dir, idx, names, embs, settings):
    path = os.path.join(output_dir, f"shard_{idx:05d}.npz")
    tmp = path + ".tmp.npz"
    np.savez(tmp, names=np.array(names), emb=np.concatenate(embs).astype(np.float16),
             **{k: np.array(v) for k, v in settings.items()})
    os.replace(tmp, path)   # atomic: a crash never leaves a half-written shard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS)
    ap.add_argument("--output-dir", default="siglip2_embeddings")
    ap.add_argument("--skip-file", default=DEFAULT_SKIP_FILE,
                    help="CSV of filenames (first column, one per row) not to embed; default "
                         "skip_images.csv next to this script (ignored if it doesn't exist). "
                         "Pass '' to skip nothing.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-patches", type=int, default=1024,
                    help="NaFlex only: max 16x16 patches per view (the processor's own "
                         "default is 256, i.e. less detail than the 384 px model)")
    ap.add_argument("--views", choices=list(N_VIEWS), default="full",
                    help="which crops to embed besides the full image (see docstring)")
    ap.add_argument("--tile-frac", type=float, default=0.6,
                    help="crop size as a fraction of the image side(s)")
    ap.add_argument("--batch-size", type=int, default=32, help="images per batch (x n_views)")
    ap.add_argument("--shard-size", type=int, default=4096, help="images per shard file")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    naflex = "naflex" in args.model.lower()
    settings = {"model": args.model, "views": args.views,
                "max_patches": args.max_patches if naflex else 0}
    proc_kwargs = {"max_num_patches": args.max_patches} if naflex else {}

    os.makedirs(args.output_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(args.output_dir, "*.tmp.npz")):
        os.remove(stale)

    existing = sorted(glob.glob(os.path.join(args.output_dir, "shard_*.npz")))
    if existing:
        old = shard_settings(existing[0])
        if old != settings:
            sys.exit(f"{args.output_dir}/ holds embeddings made with {old or 'unknown settings'}; "
                     f"this run uses {settings}. Use another --output-dir.")

    skip = set()
    if args.skip_file:
        if os.path.exists(args.skip_file):
            skip = read_skip_list(args.skip_file)
        elif args.skip_file != DEFAULT_SKIP_FILE:
            sys.exit(f"Skip file {args.skip_file} not found.")

    paths = list_images(args.dirs)
    if args.skip_file and skip:
        n_found = len(skip & {os.path.basename(p) for p in paths})
        print(f"Skip list {args.skip_file}: {len(skip)} filenames, "
              f"{n_found} of them among the images.")
    n_all = len(paths)
    paths = [p for p in paths if os.path.basename(p) not in skip]
    done = done_names(args.output_dir)
    todo = [p for p in paths if os.path.basename(p) not in done]
    n_views = N_VIEWS[args.views]
    print(f"{n_all} images found, {n_all - len(paths)} skipped, "
          f"{len(paths) - len(todo)} already embedded, {len(todo)} to do "
          f"({n_views} views per image).")
    if not todo:
        return

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"Model {args.model} on {device} ({dtype})"
          + (f", max {args.max_patches} patches per view" if naflex else ""))

    loader = DataLoader(
        ImageDataset(todo, processor, args.views, args.tile_frac, proc_kwargs),
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )

    shard_idx = len(existing)
    buf_names, buf_embs, n_errors = [], [], 0
    with open(os.path.join(args.output_dir, "errors.txt"), "a") as ferr:
        for names, inputs, errors in tqdm(loader, unit="batch"):
            for name, msg in errors:
                ferr.write(f"{name}\t{msg}\n")
            ferr.flush()
            n_errors += len(errors)
            if inputs is None:
                continue
            b, v = inputs["pixel_values"].shape[:2]
            flat = {}
            for k, t in inputs.items():
                t = t.flatten(0, 1).to(device, non_blocking=True)
                flat[k] = t.to(dtype) if k == "pixel_values" else t
            emb = embed(model, flat).view(b, v, -1).cpu().numpy()
            buf_names += names
            buf_embs.append(emb)
            if len(buf_names) >= args.shard_size:
                save_shard(args.output_dir, shard_idx, buf_names, buf_embs, settings)
                shard_idx += 1
                buf_names, buf_embs = [], []
        if buf_names:
            save_shard(args.output_dir, shard_idx, buf_names, buf_embs, settings)

    print(f"Done. Embeddings in {args.output_dir}/; {n_errors} unreadable images "
          f"(see {args.output_dir}/errors.txt).")


if __name__ == "__main__":
    main()
