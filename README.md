# SigLIP2 image embeddings

Embeds the images in `/mnt/TTP/images1` and `/mnt/TTP/images2` with SigLIP2 on a GPU
machine. Scoring tags against the embeddings is a separate, later step.

## Files

| File | Purpose |
|---|---|
| `embed_images_siglip2.py` | Embeds the images and writes the output files (shards). |
| `skip_images.csv` | Filenames that are not embedded (88,206 names, one per line). Used by default. |
| `requirements.txt` | Python packages. |

## Quick start

Run it on a machine with a CUDA GPU. On a laptop CPU it takes weeks.

```bash
pip install -r requirements.txt          # install torch/torchvision for your CUDA first
python embed_images_siglip2.py           # writes ./siglip2_embeddings/
```

The first run downloads the model, about 4.5 GB, into the Hugging Face cache. Check
`model.safetensors` afterwards, because an interrupted download can leave a truncated file
that is treated as complete. Compare its sha256 with the one shown on the model's Hugging
Face page.

With the default `skip_images.csv`, 249,846 of the 338,052 images are embedded.

## Parameters of `embed_images_siglip2.py`

| Parameter | Default | Description |
|---|---|---|
| `--dirs DIR [DIR ...]` | `/mnt/TTP/images1 /mnt/TTP/images2` | Image folders. Only the top level is read (no subfolders). Extensions: jpg, jpeg, png, webp, bmp, tif, tiff, in any case. Filenames must be unique across folders, otherwise the script stops. |
| `--output-dir DIR` | `siglip2_embeddings` | Output folder, relative to the directory you run the script from. |
| `--skip-file FILE` | `skip_images.csv` next to the script | CSV of filenames not to embed: first column, one per row, an optional `filename` header is ignored. If the default file is missing, nothing is skipped; if a file you pass is missing, the script stops. `--skip-file ''` skips nothing. |
| `--model NAME` | `google/siglip2-so400m-patch16-naflex` | Hugging Face model. NaFlex keeps the aspect ratio. The fixed-resolution alternative is `google/siglip2-so400m-patch14-384`, which squashes every view to 384×384. |
| `--max-patches N` | `1024` | NaFlex only: maximum number of 16×16 patches per view. 1024 is the most the model was trained with; a 1.39:1 photo is then seen at about 590×430 px. The processor's own default of 256 gives less detail. |
| `--views {full,halves,grid}` | `full` | Views per image. `full`: the whole image (1 view). `halves`: whole image + 2 overlapping crops along the long side (3 views, ~3× the cost). `grid`: whole image + 2×2 overlapping tiles (5 views, ~5× the cost). View 0 is always the whole image. |
| `--tile-frac F` | `0.6` | Crop size for `halves`/`grid`, as a fraction of the image side. |
| `--batch-size N` | `32` | Images per batch; the model sees `N × views` inputs at once. Lower it (e.g. 16) if the GPU runs out of memory. |
| `--shard-size N` | `4096` | Images per output file. An interruption loses at most one shard's worth of work. |
| `--workers N` | `min(8, CPU cores)` | Processes that load and resize images. |
| `--device DEV` | `cuda` if available, else `cpu` | Device; float16 on GPU, float32 on CPU. |

Examples:

```bash
python embed_images_siglip2.py --batch-size 16                # less GPU memory
python embed_images_siglip2.py --dirs /data/images1 /data/images2
python embed_images_siglip2.py --model google/siglip2-so400m-patch14-384 --views halves \
    --output-dir siglip2_embeddings_384                       # previous setup
```

## Behaviour

- **Rotation:** the rotation stored in the photo's metadata (EXIF) is applied, so rotated
  photos are embedded upright. Greyscale images are converted to RGB.
- **Resuming:** just run the same command again. Images already in a shard are skipped.
  Shards are written atomically, so a crash never leaves a broken file.
- **Settings check:** each shard records `model`, `views` and `max_patches`. Resuming into a
  folder made with other settings is refused; use another `--output-dir`.
- **Unreadable images** are skipped and listed in `<output-dir>/errors.txt`.

## Output format

`<output-dir>/shard_00000.npz`, `shard_00001.npz`, … each contain:

| Key | Shape / type | Content |
|---|---|---|
| `names` | `(n,)` str | Image filename without folder, e.g. `7008-1-74.jpg` |
| `emb` | `(n, views, 1152)` float16 | L2-normalised image embeddings; `emb[i]` belongs to `names[i]` |
| `model`, `views`, `max_patches` | scalars | Settings used (`max_patches` is 0 for the 384 px model) |

Load all shards:

```python
from embed_images_siglip2 import load_embeddings
names, emb = load_embeddings("siglip2_embeddings")
```

When the run is done, copy the whole output folder back, including `errors.txt`.
