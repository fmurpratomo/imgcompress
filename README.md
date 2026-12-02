# imgcompress

Compresses PNG and JPEG images to the **smallest file that still meets a measured
quality target** — instead of guessing at a quality number and hoping.

Most compressors ask you to pick "quality 80" and apply it to everything. But
quality 80 is wasteful on a flat screenshot and too harsh on a detailed photo.
This tool inverts that: you state how good the result has to *look*, and it
searches for the cheapest encode that gets there.

For every image it encodes, decodes, and compares the result to the original
using **SSIM**, then binary-searches the encoder settings for the smallest file
that still clears the bar. Nothing that fails the bar is ever written, and the
output is never larger than the input.

On top of that, every output stays under a **byte ceiling** — 50 KB by default —
so a folder of camera photos comes out web-ready, and each image is written
alongside a **`.txt` holding it as a base64 data URI**, ready to paste straight
into an `<img src>`.

## Install

Create and activate a virtual environment first:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Run `source .venv/bin/activate` again in every new terminal before using the
tool. Skipping the venv usually fails on macOS: Homebrew's Python refuses
`pip install` outside one ("externally-managed-environment").

Then install the dependencies:

```bash
pip install -r requirements.txt
```

Or install the `imgcompress` command:

```bash
pip install --upgrade pip   # editable installs need pip 21.3 or newer
pip install -e .
```

## Usage

```bash
python3 -m imgcompress photo.jpg                  # writes photo_compressed.jpg, <= 50 KB
python3 -m imgcompress ./pics -r -o ./small       # a whole tree, in parallel
python3 -m imgcompress ./pics -r -o ./small -f auto
python3 -m imgcompress ./pics -r --max-bytes 200kb   # a roomier ceiling
python3 -m imgcompress ./pics -r --max-bytes off     # quality target only
python3 -m imgcompress ./pics -r --no-base64         # images only, no .txt
python3 -m imgcompress shot.png --in-place --overwrite
python3 -m imgcompress photo.jpg --max-side 1920 -p balanced
python3 -m imgcompress ./pics -r --dry-run        # report savings, write nothing
```

With the ceiling on, the whole tree lands under 50 KB a file:

```
$ python3 -m imgcompress ./pics -r -o ./small

Compressing 5 image(s)
  targets: mean ssim >= 0.990, worst-1% >= 0.950, banding <= 1.00 levels
  size limit: 50.0 KB per file; anything that cannot reach it at full resolution is downscaled

  plus a .txt beside each image, holding it as data:<type>;base64,...

  screenshot.png  ✓     8.4 KB ->     1.7 KB   79.8%   png 4-colour palette, dithered, ssim 1.0000/1.000, band 0.01
                  +                   2.3 KB           screenshot.png.txt  image/png;base64
  logo.png        ✓    11.2 KB ->     2.9 KB   73.8%   png 4-colour palette, dithered, ssim 1.0000/1.000, band 0.01
                  +                   3.9 KB           logo.png.txt  image/png;base64
  portrait.jpg    ✓   479.3 KB ->    48.6 KB   89.9%   jpeg 506x899 q88 4:2:0, ssim 0.9478, size-limited
                  +                  64.8 KB           portrait.jpg.txt  image/jpg;base64
  sunset.png      ✓     3.5 MB ->    49.2 KB   98.6%   jpeg 675x506 q93 4:2:0, ssim 0.9494, size-limited
                  +                  65.7 KB           sunset.jpg.txt  image/jpg;base64
  beach.jpg       ✓     1.7 MB ->    50.0 KB   97.0%   jpeg 779x584 q90 4:2:0, ssim 0.9738, size-limited
                  +                  66.6 KB           beach.jpg.txt  image/jpg;base64

5 image(s): 5.6 MB -> 152.4 KB   saved 5.4 MB (97.3%)
largest output 50.0 KB, ceiling 50.0 KB; 3 of 5 downscaled to fit
5 base64 .txt sidecar(s) written beside the images
```

The two small images met the quality target well under the ceiling and were left
at full resolution. The three photos could not, so they were downscaled — that
is what `size-limited` means on a row.

Turn the ceiling off with `--max-bytes off` and images are judged on quality
alone — here on the five real images the preset table below uses:

```
Compressing 5 image(s)
  targets: mean ssim >= 0.990, worst-1% >= 0.950, banding <= 1.00 levels

  big_photo.png       ✓     5.0 MB ->     1.0 MB   79.0%   jpeg q83 4:2:0, ssim 0.9906/0.979, band 0.00
  graphic_banner.jpg  ✓     1.7 MB ->   852.3 KB   51.3%   jpeg q80 4:2:0, ssim 0.9900/0.958, band 0.74
  icon_alpha.png      ✓   217.7 KB ->   157.9 KB   27.5%   png lossless, ssim 1.0000/1.000, band 0.00
  photo_camera.jpg    ✓     1.4 MB ->   735.6 KB   48.3%   jpeg q81 4:2:0, ssim 0.9932/0.953, band 0.69
  screenshot.png      ✓   257.4 KB ->    68.4 KB   73.4%   png 32-colour palette, dithered, ssim 0.9998/0.996, band 0.01

5 image(s): 8.6 MB -> 2.8 MB   saved 5.7 MB (67.1%)
```

## Web UI

Prefer to pick images in a browser? Start the local web front end:

```bash
python3 -m imgcompress.web          # or: imgcompress-web, after pip install -e .
```

It opens `http://127.0.0.1:8000` (or the next free port). Drop images on the
page, choose them with the button, or paste one from the clipboard. Each result
shows:

- a **before/after slider**, to see what the compression actually did;
- the sizes, the saving, the shipped format and dimensions, and the measured
  SSIM — with a *Downscaled to fit* badge when the size ceiling decided it;
- **Download**, and **Copy base64** for the same `data:` URI the CLI's `.txt`
  sidecar holds.

The settings across the top are the CLI's: the quality preset, the size
ceiling (50 KB by default; empty for none), the output format and a maximum
side. Change them and an *Apply new settings* button re-runs what is already on
the page. Images compress in parallel, one per worker process.

It is the same code path as the CLI, run on bytes in memory — nothing is
written to disk on the server, and downloads go straight to your browser.
It needs nothing beyond Pillow and numpy.

```bash
python3 -m imgcompress.web --port 9000 --no-browser
python3 -m imgcompress.web --host 0.0.0.0    # reachable from your phone, on a network you trust
```

There is no login, so it listens on `127.0.0.1` only unless you pass `--host`.
The JSON API behind the page (`POST /api/compress` with the raw image as the
body) is described at the top of [`imgcompress/web.py`](imgcompress/web.py).

## The size ceiling

`--max-bytes` (default `50kb`) is a hard limit on each file written. The quality
target still decides the result whenever it can: if the cheapest encode that
clears the bar already fits, that is what ships, untouched.

When it does not fit, the ceiling wins and **resolution is what gives**. A 12 MP
photo cannot reach 50 KB at full resolution — even the lowest quality is an order
of magnitude too big, and forcing it there just produces a blocky mess. So the
tool tries a ladder of resolutions, finds the best quality that fits at each, and
then *measures* which result actually looks best, comparing every candidate
against the original at one common viewing size. The aspect ratio is preserved,
and in `keep`/`auto` mode both JPEG and PNG are tried, because at a small budget
a screenshot forced to JPEG comes back with ringing all over the text where a
reduced palette stays crisp.

Such a row is marked `size-limited` and prints its shipped dimensions and its
measured SSIM — the quality target was deliberately abandoned to meet the
ceiling, so the worst-1% and banding guards that accompany it are not reported.

```bash
python3 -m imgcompress ./pics -r -o ./small                   # <= 50 KB each
python3 -m imgcompress ./pics -r -o ./small --max-bytes 1mb   # roomier
python3 -m imgcompress ./pics -r -o ./small --max-bytes off   # quality only
```

## The base64 sidecars

Every image written gets a `.txt` next to it containing exactly one line — the
image as a data URI, nothing else:

```
./small/beach.jpg       51,168 bytes
./small/beach.jpg.txt   data:image/jpg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD…
```

```html
<img src="data:image/jpg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD…">
```

Details worth knowing:

- **The name is the image's own name plus `.txt`** — `beach.jpg.txt`, not
  `beach.txt`. Compressing both `a.png` and `a.jpg` into one directory would
  otherwise give the two sidecars the same name.
- **The media type matches the bytes**: `image/jpg` for JPEG, `image/png` for
  PNG, `image/webp` for WebP. JPEG is deliberately spelled `image/jpg` rather
  than the registered `image/jpeg`; browsers accept it, because a data URI's
  payload is sniffed rather than taken on trust from the label.
- **No trailing newline**, so the whole file *is* the URI — `open(f).read()`
  needs no stripping.
- Base64 costs about **4/3 of the image**, so a 50 KB JPEG lands around 67 KB of
  text. Budget for that if the ceiling is what matters to you.
- `--no-base64` turns them off. In the library the same string is on the result:
  `compress_image(...).data_uri`.

## Presets

Pick with `-p`. Measured on five real images (photos, a UI screenshot, an icon
with transparency), with `-f auto` and `--max-bytes off` — these are
quality-target savings, with no ceiling involved:

| preset | 5 MP photo | 12 MP photo | 12 MP graphic | screenshot | icon+alpha | **total** |
|---|---|---|---|---|---|---|
| `max`      | 76% | 24% | 27% | 73% | 27% | **56%** |
| `high` ⟵ default | 79% | 48% | 51% | 73% | 27% | **67%** |
| `balanced` | 81% | 62% | 65% | 76% | 27% | **73%** |
| `small`    | 83% | 70% | 73% | 80% | 27% | **77%** |
| `tiny`     | 85% | 78% | 80% | 80% | 27% | **81%** |

What they land on in practice:

- **`max`** — visually lossless, roughly JPEG q90. For archival or print masters.
- **`high`** (default) — roughly q80. Artifacts need pixel-peeping to find.
- **`balanced`** — roughly q70. Still clean at 100% zoom. A good choice for the web.
- **`small`** — roughly q57. Slight softening of fine texture up close.
- **`tiny`** — roughly q42. Fine for thumbnails and previews, not for originals.

For a specific number instead of a preset, use `-t/--target` (e.g. `-t 0.993`).

## How the quality target works

Three numbers come out of the comparison, and an encode has to satisfy **all
three** before it is allowed to win:

| | what it measures | default at `-p high` | override |
|---|---|---|---|
| mean SSIM | overall fidelity | ≥ 0.990 | `-t` |
| worst 1% | how bad the worst regions get | ≥ 0.950 | `--target-low` |
| banding | local mean shift in smooth areas, in 8-bit levels | ≤ 1.00 | `--target-flat` |

**The worst-1% floor** catches localised damage that a good average hides. A
photo can average 0.99 while one flat patch of sky shows obvious 8×8 blocking.
It defaults to 5× the mean's error budget, calibrated on real photos so both
guards bind at about the same quality: fine texture naturally scores low on
SSIM, so a tighter factor would reject good encodes and a looser one would let
blocking through.

**The banding guard** covers a blind spot in SSIM itself. SSIM normalises by
local contrast and carries a large stabiliser (C2 = 58.5), so the tiny
variances in smooth regions barely move it — a gradient quantised to 32 colours
until it is *visibly striped* still scores 0.991 mean and 0.963 worst-1%, and
sails past both SSIM guards. That is exactly where the eye is most sensitive.
Measuring the local mean shift, but only over pixels the original left smooth,
separates the cases cleanly:

| | mean | worst 1% | banding |
|---|---|---|---|
| 12 MP photo at q81 (good) | 0.9932 | 0.953 | **0.70** |
| screenshot, 32 colours (good) | 0.9998 | 0.996 | **0.01** |
| gradient, 32 colours (visibly striped) | 0.9910 | 0.963 | **1.51** |
| 12 MP photo at q40 (bad) | 0.9817 | 0.854 | **1.91** |

Good encodes land under 0.75; visible banding starts around 1.5. With the guard
in place the same gradient gets 64 colours instead of 32 and comes out clean.
It costs nothing on photos — grain is not banding, and textured regions are
excluded from the measurement entirely.

**Resolution matters too.** Quality is measured at full resolution (up to
`--metric-max-side`, default 4096). Measuring a 12 MP photo downscaled to
2048px reported SSIM 0.988 where the true value was 0.983, and the worst-1%
figure went from a reassuring 0.956 to an honest 0.866 — downscaling averages
artifacts away. Lowering `--metric-max-side` is faster, but it flatters the
result.

## What it does per format

**JPEG** — binary-searches quality, always with optimised Huffman tables and a
progressive scan (smaller, and renders sooner over a network). Tries 4:2:0
chroma subsampling first and falls back to full 4:4:4 chroma when subsampling
can't hit the target — which is what saturated edges like red text need.
Grayscale images are encoded as grayscale.

**PNG** — reduces the mode losslessly first (drops a fully-opaque alpha channel,
demotes grayscale-in-RGB to grayscale, builds an exact palette when the image
really has ≤256 colours), then searches for the fewest palette colours that
still clear the quality bar. The ladder is chosen to land on PNG's bit-depth
boundaries, where the real savings are. Dithering is searched with and without,
keeping whichever is smaller — it helps gradients but costs bytes. Use
`--lossless` to skip quantisation entirely and get a bit-exact result.

**`-f auto`** picks whichever of PNG or JPEG is smaller at the same measured
quality. This is the big one for photographic PNGs: one 5 MB screenshot-of-a-photo
in the table above goes from **4.9% saved to 79%** because PNG is simply the wrong
container for it. Auto never converts an image with real transparency to JPEG.
In the default `keep` mode the tool says so in a note rather than switching
formats behind your back.

**WebP** is available with `-f webp` if you want it, but the default leaves your
formats alone.

## Notes

- **Metadata**: EXIF is dropped by default (it carries GPS and camera data, and
  costs bytes); orientation is baked into the pixels first, so nothing rotates.
  Pass `--keep-exif` to preserve it. The ICC colour profile is **kept** by
  default, so colours don't shift — `--strip-icc` drops it.
- **Safety**: existing files are never overwritten without `--overwrite`, writes
  go through a temp file and an atomic rename, and `--in-place` additionally
  requires `--overwrite`. Original modification times are preserved.
- **Failures don't stop a batch** — a corrupt file is reported and the rest keep
  going. The exit code is non-zero if anything failed.
- If an image genuinely can't reach the target even at maximum quality (heavy
  grain, pure noise), it's marked `!` and the best available encode is kept.
  The tool says so rather than pretending it succeeded.
- **One input, one image out.** The ceiling is applied to the file that gets
  written, not to a second copy beside it; `-o ./small` mirrors your tree with
  the original filenames. An extension can still change (a photographic PNG
  becomes a `.jpg`) when that is the only way to fit — and the base64 sidecar
  follows the name it actually ended up with.
- Forcing a format (`-f png` on a photo, say) can legitimately produce a
  *larger* file. That is allowed, because you asked for it, and the row is
  marked `larger than the input`. In `keep` and `auto` mode the original is
  returned instead.
- **Quality is measured against the file you hand it**, not against some
  original that no longer exists. Running the tool on its own output will
  shrink it again, because the previous result is now the reference. Compress
  from your masters, once — don't re-run it over a folder repeatedly.
- Animated GIF/APNG is not a target: only the first frame is kept, and that's
  called out in the output.

## Library use

```python
from pathlib import Path
from imgcompress import Options, compress_image

out = compress_image(Path("photo.jpg").read_bytes(), Options(target_ssim=0.985))
print(f"{out.saved_pct:.1f}% smaller, ssim {out.ssim:.4f} "
      f"(worst 1%: {out.ssim_low:.3f}, banding: {out.flat_err:.2f})")
Path("photo.min.jpg").write_bytes(out.data)
Path("photo.min.jpg.txt").write_text(out.data_uri)  # data:image/jpg;base64,…
```

`--json` gives the same detail from the CLI for scripting.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

76 tests, no dependencies beyond Pillow and numpy.
