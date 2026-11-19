"""Test suite. Run with:  python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imgcompress import Options, compress_file, compress_image  # noqa: E402
from imgcompress.cli import build_parser, collect_inputs, main, parse_size  # noqa: E402
from imgcompress.core import (  # noqa: E402
    _exact_palette,
    _is_grayscale,
    _is_opaque,
    output_path_for,
    prepare,
)
from imgcompress.metrics import _gaussian_kernel, _ssim_slab, compare, ssim_map  # noqa: E402
from imgcompress.options import PRESETS  # noqa: E402
from imgcompress.web import make_server, options_from_query  # noqa: E402


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------


def photo_like(w: int = 640, h: int = 480, seed: int = 0) -> Image.Image:
    """Gradients, shapes and grain - compressible, but not trivially so.

    The grain is generated at half resolution and scaled up. Real sensor noise
    is spatially correlated by the demosaic and the lens; i.i.d. per-pixel
    noise is not a photo, it is a worst case no encoder can reproduce, and
    testing against it would just measure the fixture.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 120 + 100 * np.sin(xx / 90.0) + 30 * np.cos(yy / 55.0)
    g = 130 + 90 * np.cos((xx + yy) / 110.0)
    b = 140 + 80 * np.sin(yy / 70.0)
    a = np.stack([r, g, b], axis=-1)
    a[h // 4 : h // 2, w // 4 : w // 2] = [210, 60, 40]
    a[2 * h // 3 :, : w // 3] = [30, 90, 180]

    grain = rng.normal(0, 4.0, ((h + 1) // 2, (w + 1) // 2, 3)).astype(np.float32)
    grain = np.asarray(
        Image.fromarray(np.clip(grain + 128, 0, 255).astype(np.uint8), "RGB").resize(
            (w, h), Image.BILINEAR
        ),
        dtype=np.float32,
    ) - 128.0
    return Image.fromarray(np.clip(a + grain, 0, 255).astype(np.uint8), "RGB")


def pure_noise(w: int = 300, h: int = 300) -> Image.Image:
    """Incompressible by construction - used to test the give-up path."""
    rng = np.random.default_rng(7)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


def flat_ui(w: int = 400, h: int = 300) -> Image.Image:
    img = Image.new("RGB", (w, h), (28, 30, 34))
    px = img.load()
    for y in range(40, 120):
        for x in range(20, 380):
            px[x, y] = (240, 240, 245)
    for y in range(160, 200):
        for x in range(20, 200):
            px[x, y] = (60, 140, 220)
    return img


def with_alpha(w: int = 200, h: int = 200) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) < (w / 3) ** 2
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 0], a[..., 1], a[..., 2] = 220, 80, 60
    a[..., 3] = np.where(mask, 255, 0)
    a[: h // 4, :, 3] = 128  # a genuinely semi-transparent band
    return Image.fromarray(a, "RGBA")


def gradient(w: int = 600, h: int = 400) -> Image.Image:
    """A smooth sky-like ramp - the case palette quantisation bands."""
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    a = np.stack([60 + 120 * yy / h, 90 + 110 * yy / h, 180 + 60 * yy / h], axis=-1)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def to_bytes(img: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


# --------------------------------------------------------------------------
# metric
# --------------------------------------------------------------------------


class TestMetric(unittest.TestCase):
    def test_identical_images_score_one(self):
        img = photo_like()
        mean, low, flat = compare(img, img.copy())
        self.assertAlmostEqual(mean, 1.0, places=5)
        self.assertAlmostEqual(low, 1.0, places=5)
        self.assertLess(flat, 0.05)

    def test_degradation_lowers_score(self):
        img = photo_like()
        scores = []
        for q in (20, 50, 90):
            enc = to_bytes(img, "JPEG", quality=q)
            scores.append(compare(img, Image.open(io.BytesIO(enc)))[0])
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[1], scores[2])
        self.assertLess(scores[2], 1.0)

    def test_banding_matches_single_slab(self):
        rng = np.random.default_rng(1)
        a = (rng.random((1300, 700), dtype=np.float32) * 255).astype(np.float32)
        b = a + rng.normal(0, 5, a.shape).astype(np.float32)
        one = _ssim_slab(a.copy(), b.copy(), _gaussian_kernel(11))
        many = ssim_map(a.copy(), b.copy(), band=256)
        np.testing.assert_allclose(one, many, atol=1e-5)

    def test_percentile_catches_local_damage(self):
        """A small ruined region must show up in `low` even when `mean` is fine."""
        img = photo_like()
        broken = img.copy()
        broken.paste(Image.new("RGB", (60, 60), (0, 0, 0)), (30, 30))
        mean, low, _ = compare(img, broken)
        self.assertGreater(mean, 0.95)
        self.assertLess(low, 0.5)

    def test_alpha_difference_is_detected(self):
        img = with_alpha()
        broken = img.copy()
        broken.putalpha(Image.new("L", img.size, 255))
        mean = compare(img, broken)[0]
        self.assertLess(mean, 0.9)

    def test_tiny_images_do_not_crash(self):
        for size in ((1, 1), (2, 3), (5, 5), (12, 4)):
            a = Image.new("RGB", size, (10, 20, 30))
            mean, low, _ = compare(a, a.copy())
            self.assertGreaterEqual(mean, 0.99)
            self.assertGreaterEqual(low, 0.99)

    def test_flat_error_detects_banding_that_ssim_misses(self):
        """The whole point of the third guard: SSIM alone waves banding through."""
        grad = gradient()
        banded = grad.quantize(
            colors=32, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG
        ).convert("RGB")
        mean, low, flat = compare(grad, banded)
        self.assertGreater(mean, 0.99)   # SSIM says this is fine...
        self.assertGreater(low, 0.95)    # ...and so does the percentile...
        self.assertGreater(flat, 1.4)    # ...but it is visibly banded.

    def test_flat_error_falls_as_colours_rise(self):
        grad = gradient()
        errs = []
        for n in (16, 32, 64, 128):
            q = grad.quantize(
                colors=n, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG
            ).convert("RGB")
            errs.append(compare(grad, q)[2])
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_flat_error_ignores_textured_images(self):
        """Noise is not banding: a grainy photo must not trip the guard."""
        img = photo_like()
        enc = to_bytes(img, "JPEG", quality=90, optimize=True, progressive=True)
        self.assertLess(compare(img, Image.open(io.BytesIO(enc)))[2], 1.0)

    def test_size_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare(Image.new("RGB", (10, 10)), Image.new("RGB", (11, 10)))


# --------------------------------------------------------------------------
# options
# --------------------------------------------------------------------------


class TestOptions(unittest.TestCase):
    def test_derived_floor(self):
        self.assertAlmostEqual(Options(target_ssim=0.99).effective_low(), 0.95, places=6)

    def test_explicit_floor_wins(self):
        o = Options(target_ssim=0.99, target_ssim_low=0.80)
        self.assertEqual(o.effective_low(), 0.80)

    def test_derived_banding_budget(self):
        self.assertAlmostEqual(Options(target_ssim=0.99).effective_flat(), 1.0, places=6)
        self.assertEqual(Options(target_flat_err=0.25).effective_flat(), 0.25)

    def test_accepts_requires_all_three(self):
        o = Options(target_ssim=0.99)
        self.assertTrue(o.accepts(0.995, 0.96, 0.5))
        self.assertFalse(o.accepts(0.995, 0.90, 0.5))   # good mean, bad worst-case
        self.assertFalse(o.accepts(0.980, 0.99, 0.5))   # good worst-case, bad mean
        self.assertFalse(o.accepts(0.995, 0.96, 2.0))   # both fine, but banded


# --------------------------------------------------------------------------
# image helpers
# --------------------------------------------------------------------------


class TestHelpers(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(parse_size("50kb"), 50 * 1024)
        self.assertEqual(parse_size("50 KB"), 50 * 1024)
        self.assertEqual(parse_size("500k"), 500 * 1024)
        self.assertEqual(parse_size("1mb"), 1024 ** 2)
        self.assertEqual(parse_size("51200"), 51200)
        self.assertEqual(parse_size("off"), 0)
        for bad in ("huge", "10"):  # unparseable, and too small to hold an image
            with self.assertRaises(SystemExit):
                parse_size(bad)

    def test_grayscale_detection(self):
        self.assertTrue(_is_grayscale(Image.new("RGB", (8, 8), (77, 77, 77))))
        self.assertFalse(_is_grayscale(Image.new("RGB", (8, 8), (77, 78, 77))))
        self.assertTrue(_is_grayscale(Image.new("L", (8, 8), 12)))

    def test_opacity_detection(self):
        self.assertTrue(_is_opaque(Image.new("RGB", (8, 8))))
        self.assertTrue(_is_opaque(Image.new("RGBA", (8, 8), (1, 2, 3, 255))))
        self.assertFalse(_is_opaque(with_alpha()))

    def test_exact_palette_roundtrips_losslessly(self):
        img = flat_ui()
        pal = _exact_palette(img)
        self.assertIsNotNone(pal)
        self.assertEqual(pal.mode, "P")
        np.testing.assert_array_equal(np.asarray(pal.convert("RGB")), np.asarray(img))

    def test_exact_palette_declines_rich_images(self):
        self.assertIsNone(_exact_palette(photo_like()))

    def test_prepare_applies_exif_orientation(self):
        img = Image.new("RGB", (40, 20), (5, 5, 200))
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90
        data = to_bytes(img, "JPEG", exif=exif)
        out = prepare(Image.open(io.BytesIO(data)), Options(), for_jpeg=True)
        self.assertEqual(out.size, (20, 40))

    def test_prepare_flattens_alpha_for_jpeg(self):
        out = prepare(with_alpha(), Options(background=(255, 255, 255)), for_jpeg=True)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((5, 195)), (255, 255, 255))  # corner was transparent

    def test_prepare_resizes_to_max_side(self):
        out = prepare(photo_like(800, 400), Options(max_side=200), for_jpeg=False)
        self.assertEqual(max(out.size), 200)
        self.assertEqual(out.size, (200, 100))

    def test_prepare_demotes_grayscale_rgb(self):
        img = Image.merge("RGB", [Image.new("L", (20, 20), 90)] * 3)
        self.assertEqual(prepare(img, Options(), for_jpeg=True).mode, "L")


# --------------------------------------------------------------------------
# compression
# --------------------------------------------------------------------------


class TestCompress(unittest.TestCase):
    def test_jpeg_meets_target_and_shrinks(self):
        src = to_bytes(photo_like(800, 600), "JPEG", quality=97)
        opts = Options()
        out = compress_image(src, opts)
        self.assertEqual(out.fmt, "jpeg")
        self.assertTrue(out.met_target)
        self.assertTrue(opts.accepts(out.ssim, out.ssim_low, out.flat_err))
        self.assertLess(out.size, out.original_size)

    def test_stricter_preset_gives_bigger_file(self):
        src = to_bytes(photo_like(600, 400), "JPEG", quality=97)
        small = compress_image(src, Options(target_ssim=0.97))
        best = compress_image(src, Options(target_ssim=0.995))
        self.assertLess(small.size, best.size)
        self.assertLessEqual(small.ssim, best.ssim)

    def test_png_quantisation_shrinks_flat_art(self):
        src = to_bytes(flat_ui())
        out = compress_image(src, Options())
        self.assertEqual(out.fmt, "png")
        self.assertTrue(out.met_target)
        self.assertLess(out.size, out.original_size)

    def test_gradient_is_not_left_banded(self):
        """Regression: the default preset used to ship a visibly banded ramp."""
        src = to_bytes(gradient())
        opts = Options()
        out = compress_image(src, opts)
        self.assertLessEqual(out.flat_err, opts.effective_flat())
        self.assertLess(out.flat_err, 1.4)
        self.assertLess(out.size, out.original_size)

    def test_looser_presets_tolerate_more_banding(self):
        src = to_bytes(gradient())
        strict = compress_image(src, Options(target_ssim=0.995))
        loose = compress_image(src, Options(target_ssim=0.965))
        self.assertLess(strict.flat_err, loose.flat_err)
        self.assertLess(loose.size, strict.size)

    def test_png_lossless_mode_is_exact(self):
        src = to_bytes(photo_like(300, 200))
        out = compress_image(src, Options(png_lossless=True))
        np.testing.assert_array_equal(
            np.asarray(Image.open(io.BytesIO(out.data)).convert("RGB")),
            np.asarray(Image.open(io.BytesIO(src)).convert("RGB")),
        )

    def test_alpha_survives_png_compression(self):
        src = to_bytes(with_alpha())
        out = compress_image(src, Options())
        result = Image.open(io.BytesIO(out.data)).convert("RGBA")
        self.assertEqual(result.getpixel((5, 195))[3], 0)     # still transparent
        self.assertEqual(result.getpixel((100, 100))[3], 255)  # still opaque

    def test_dense_444_encode_does_not_overflow_the_buffer(self):
        """Regression: progressive 4:4:4 on noise used to raise OSError."""
        from imgcompress.core import _encode_jpeg

        img = pure_noise(400, 400)
        for q in (80, 90, 95):
            data = _encode_jpeg(img, q, 0, {})
            self.assertEqual(Image.open(io.BytesIO(data)).size, (400, 400))

    def test_never_grows_the_file(self):
        """An already-tight JPEG must come back no larger than it went in."""
        src = to_bytes(photo_like(400, 300), "JPEG", quality=35, optimize=True)
        out = compress_image(src, Options(target_ssim=0.999))
        self.assertLessEqual(out.size, out.original_size)

    def test_auto_format_switches_photo_png_to_jpeg(self):
        src = to_bytes(photo_like(600, 450))
        keep = compress_image(src, Options())
        auto = compress_image(src, Options(out_format="auto"))
        self.assertEqual(auto.fmt, "jpeg")
        self.assertLess(auto.size, keep.size)

    def test_auto_format_keeps_png_when_alpha_present(self):
        out = compress_image(to_bytes(with_alpha()), Options(out_format="auto"))
        self.assertEqual(out.fmt, "png")

    def test_forced_jpeg_from_png_input(self):
        out = compress_image(to_bytes(flat_ui()), Options(out_format="jpeg"))
        self.assertEqual(out.fmt, "jpeg")
        self.assertEqual(Image.open(io.BytesIO(out.data)).format, "JPEG")

    def test_webp_output(self):
        out = compress_image(to_bytes(photo_like(300, 300)), Options(out_format="webp"))
        self.assertEqual(Image.open(io.BytesIO(out.data)).format, "WEBP")

    def test_resize_is_reflected_in_result(self):
        out = compress_image(to_bytes(photo_like(800, 600), "JPEG", quality=95),
                             Options(max_side=320))
        self.assertEqual((out.width, out.height), (320, 240))
        self.assertEqual(Image.open(io.BytesIO(out.data)).size, (320, 240))

    def test_exif_dropped_by_default_and_kept_on_request(self):
        img = photo_like(200, 150)
        exif = Image.Exif()
        exif[0x010F] = "TestCam"
        src = to_bytes(img, "JPEG", quality=97, exif=exif)
        self.assertNotIn(0x010F, Image.open(io.BytesIO(
            compress_image(src, Options()).data)).getexif())
        self.assertIn(0x010F, Image.open(io.BytesIO(
            compress_image(src, Options(keep_exif=True)).data)).getexif())

    def test_unreachable_target_is_reported_not_faked(self):
        """Pure noise cannot be compressed to a high SSIM; say so, don't pretend."""
        src = to_bytes(pure_noise(), "PNG")
        # Cap the search space so the target is genuinely out of reach.
        out = compress_image(
            src, Options(target_ssim=0.999, out_format="jpeg", max_quality=40)
        )
        self.assertFalse(out.met_target)
        self.assertLess(out.ssim, 0.999)
        Image.open(io.BytesIO(out.data)).load()  # still returns a usable image

    def test_corrupt_input_raises(self):
        with self.assertRaises(Exception):
            compress_image(b"this is not an image", Options())


# --------------------------------------------------------------------------
# files and CLI
# --------------------------------------------------------------------------


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def write(self, name: str, img: Image.Image, **kw) -> Path:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(to_bytes(img, "JPEG" if p.suffix == ".jpg" else "PNG", **kw))
        return p

    def test_output_path_variants(self):
        src = Path("/a/b/pic.png")
        self.assertEqual(output_path_for(src, "png", None, None, "_c", False),
                         Path("/a/b/pic_c.png"))
        self.assertEqual(output_path_for(src, "png", None, None, "_c", True), src)
        self.assertEqual(output_path_for(src, "jpeg", None, None, "_c", True),
                         Path("/a/b/pic.jpg"))
        # In place on a .jpeg must replace it, not drop a .jpg beside it.
        for name in ("pic.jpeg", "pic.JPG", "pic.jpe"):
            p = Path("/a/b") / name
            self.assertEqual(output_path_for(p, "jpeg", None, None, "_c", True), p)
        self.assertEqual(
            output_path_for(Path("/a/b/sub/pic.png"), "png", Path("/out"), Path("/a/b"), "_c", False),
            Path("/out/sub/pic.png"))

    def test_compress_file_writes_and_preserves_mtime(self):
        src = self.write("p.jpg", photo_like(400, 300), quality=97)
        before = src.stat().st_mtime
        res = compress_file(src, Options(), out_dir=self.dir / "out", root=self.dir)
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.output.exists())
        self.assertLess(res.output.stat().st_size, src.stat().st_size)
        self.assertAlmostEqual(res.output.stat().st_mtime, before, places=0)

    def test_dry_run_writes_nothing(self):
        src = self.write("p.png", flat_ui())
        res = compress_file(src, Options(), out_dir=self.dir / "out", dry_run=True)
        self.assertTrue(res.ok)
        self.assertFalse(res.output.exists())

    def test_refuses_to_clobber_without_permission(self):
        src = self.write("p.png", flat_ui())
        (self.dir / "p_compressed.png").write_bytes(b"keep me")
        res = compress_file(src, Options())
        self.assertFalse(res.ok)
        self.assertIn("refusing to overwrite", res.error)
        self.assertEqual((self.dir / "p_compressed.png").read_bytes(), b"keep me")

    def test_unreadable_file_is_reported_not_raised(self):
        bad = self.dir / "bad.png"
        bad.write_bytes(b"nope")
        res = compress_file(bad, Options())
        self.assertFalse(res.ok)
        self.assertIsNone(res.encoded)

    def test_max_bytes_is_a_hard_ceiling(self):
        src = self.write("big.jpg", photo_like(640, 480), quality=97)
        res = compress_file(src, Options(), out_dir=self.dir / "out", root=self.dir,
                            max_bytes=8 * 1024)
        self.assertTrue(res.ok, res.error)
        self.assertLessEqual(res.output.stat().st_size, 8 * 1024)
        self.assertTrue(res.encoded.capped)
        # Resolution is what gave; the aspect ratio survived it.
        w, h = Image.open(res.output).size
        self.assertLess(w, 640)
        self.assertAlmostEqual(w / h, 640 / 480, places=2)

    def test_only_one_image_is_written_per_image(self):
        src = self.write("big.jpg", photo_like(640, 480), quality=97)
        out = self.dir / "out"
        res = compress_file(src, Options(), out_dir=out, root=self.dir, max_bytes=8 * 1024)
        self.assertTrue(res.ok, res.error)
        self.assertEqual([f.name for f in out.rglob("*") if f.is_file()], ["big.jpg"])
        self.assertIsNone(res.text_output)

    def test_no_ceiling_keeps_the_quality_targeted_encode(self):
        src = self.write("big.jpg", photo_like(640, 480), quality=97)
        capped = compress_file(src, Options(), out_dir=self.dir / "a", root=self.dir,
                               max_bytes=8 * 1024)
        free = compress_file(src, Options(), out_dir=self.dir / "b", root=self.dir)
        self.assertTrue(free.ok, free.error)
        self.assertFalse(free.encoded.capped)
        self.assertGreater(free.encoded.size, capped.encoded.size)
        self.assertEqual(Image.open(free.output).size, (640, 480))
        self.assertGreaterEqual(free.encoded.ssim, Options().target_ssim)

    def test_image_already_under_the_ceiling_is_untouched_by_it(self):
        src = self.write("ui.png", flat_ui())
        res = compress_file(src, Options(), out_dir=self.dir / "out", root=self.dir,
                            max_bytes=50 * 1024)
        self.assertTrue(res.ok, res.error)
        self.assertFalse(res.encoded.capped)
        self.assertEqual(Image.open(res.output).size, flat_ui().size)

    def test_cli_default_ceiling_is_50kb(self):
        self.assertEqual(parse_size(build_parser().parse_args(["x.png"]).max_bytes),
                         50 * 1024)

    def test_cli_caps_every_output_and_mirrors_the_tree(self):
        self.write("a.png", flat_ui())
        self.write("nested/b.jpg", photo_like(640, 480), quality=97)
        out = self.dir / "out"
        code = main([str(self.dir), "-r", "-o", str(out), "--no-base64",
                     "--max-bytes", "8kb", "-q", "-j", "1"])
        self.assertEqual(code, 0)
        written = sorted(f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file())
        self.assertEqual(written, ["a.png", "nested/b.jpg"])
        for f in written:
            self.assertLessEqual((out / f).stat().st_size, 8 * 1024)

    def test_base64_sidecar_holds_a_decodable_data_uri(self):
        src = self.write("p.jpg", photo_like(320, 240), quality=95)
        out = self.dir / "out"
        res = compress_file(src, Options(), out_dir=out, root=self.dir, base64_text=True)
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.text_output, out / "p.jpg.txt")

        text = res.text_output.read_text()
        self.assertTrue(text.startswith("data:image/jpg;base64,"), text[:40])
        self.assertEqual(text, text.strip())  # nothing but the URI itself
        raw = base64.b64decode(text.split(",", 1)[1], validate=True)
        self.assertEqual(raw, res.output.read_bytes())
        Image.open(io.BytesIO(raw)).load()  # a real image came back out

    def test_sidecar_media_type_follows_the_written_format(self):
        png = compress_file(self.write("a.png", flat_ui()), Options(),
                            out_dir=self.dir / "o1", root=self.dir, base64_text=True)
        jpg = compress_file(self.write("b.jpg", photo_like(320, 240), quality=95),
                            Options(), out_dir=self.dir / "o2", root=self.dir,
                            base64_text=True)
        self.assertEqual(png.encoded.media_type, "image/png")
        self.assertEqual(jpg.encoded.media_type, "image/jpg")
        self.assertTrue(png.text_output.read_text().startswith("data:image/png;base64,"))
        self.assertTrue(jpg.text_output.read_text().startswith("data:image/jpg;base64,"))

    def test_sidecar_is_named_after_the_image_it_holds(self):
        """Both stems land on "a" in the output dir; the sidecars must not collide."""
        self.write("a.png", flat_ui())
        self.write("a.jpg", photo_like(320, 240), quality=95)
        out = self.dir / "out"
        self.assertEqual(main([str(self.dir), "-o", str(out), "-q", "-j", "1"]), 0)
        self.assertEqual(
            sorted(f.name for f in out.rglob("*") if f.is_file()),
            ["a.jpg", "a.jpg.txt", "a.png", "a.png.txt"],
        )

    def test_dry_run_writes_no_sidecar(self):
        src = self.write("p.png", flat_ui())
        res = compress_file(src, Options(), out_dir=self.dir / "out",
                            base64_text=True, dry_run=True)
        self.assertTrue(res.ok)
        self.assertIsNotNone(res.text_output)
        self.assertFalse(res.text_output.exists())

    def test_refuses_to_clobber_an_existing_sidecar(self):
        src = self.write("p.png", flat_ui())
        out = self.dir / "out"
        out.mkdir()
        (out / "p.png.txt").write_bytes(b"keep me")
        res = compress_file(src, Options(), out_dir=out, root=self.dir, base64_text=True)
        self.assertFalse(res.ok)
        self.assertIn("refusing to overwrite", res.error)
        self.assertEqual((out / "p.png.txt").read_bytes(), b"keep me")
        self.assertFalse((out / "p.png").exists())  # nothing written at all

    def test_cli_writes_sidecars_by_default(self):
        self.write("a.png", flat_ui())
        out = self.dir / "out"
        self.assertEqual(main([str(self.dir), "-o", str(out), "-q", "-j", "1"]), 0)
        self.assertTrue((out / "a.png.txt").read_text().startswith("data:image/png;base64,"))
        self.assertEqual(main([str(self.dir), "-o", str(self.dir / "off"),
                               "--no-base64", "-q", "-j", "1"]), 0)
        self.assertEqual([f.name for f in (self.dir / "off").rglob("*") if f.is_file()],
                         ["a.png"])

    def test_collect_inputs_recursion_and_filtering(self):
        self.write("a.png", flat_ui())
        self.write("nested/b.jpg", photo_like(100, 100), quality=90)
        (self.dir / "notes.txt").write_text("ignore me")
        shallow, _ = collect_inputs([str(self.dir)], recursive=False)
        deep, root = collect_inputs([str(self.dir)], recursive=True)
        self.assertEqual([p.name for p in shallow], ["a.png"])
        self.assertEqual(sorted(p.name for p in deep), ["a.png", "b.jpg"])
        self.assertEqual(root, self.dir)

    def test_collect_inputs_deduplicates(self):
        p = self.write("a.png", flat_ui())
        files, _ = collect_inputs([str(p), str(p)], recursive=False)
        self.assertEqual(len(files), 1)

    def test_cli_end_to_end(self):
        self.write("a.png", flat_ui())
        self.write("b.jpg", photo_like(300, 200), quality=97)
        out = self.dir / "out"
        code = main([str(self.dir), "-o", str(out), "-q", "-j", "1"])
        self.assertEqual(code, 0)
        self.assertTrue((out / "a.png").exists())
        self.assertTrue((out / "b.jpg").exists())

    def test_cli_rejects_conflicting_flags(self):
        self.write("a.png", flat_ui())
        with self.assertRaises(SystemExit):
            main([str(self.dir), "--in-place", "-o", str(self.dir / "x")])
        with self.assertRaises(SystemExit):
            main([str(self.dir), "--in-place"])  # no --overwrite

    def test_in_place_replaces_jpeg_extension_file(self):
        src = self.dir / "p.jpeg"
        src.write_bytes(to_bytes(photo_like(300, 200), "JPEG", quality=97))
        before = src.stat().st_size
        self.assertEqual(main([str(src), "--in-place", "--overwrite", "-q", "-j", "1"]), 0)
        self.assertLess(src.stat().st_size, before)
        self.assertFalse((self.dir / "p.jpg").exists())

    def test_cli_in_place(self):
        src = self.write("a.png", flat_ui())
        before = src.stat().st_size
        self.assertEqual(main([str(src), "--in-place", "--overwrite", "-q", "-j", "1"]), 0)
        self.assertLess(src.stat().st_size, before)
        Image.open(src).load()  # still a valid image


# --------------------------------------------------------------------------
# web front end
# --------------------------------------------------------------------------


class TestWeb(unittest.TestCase):
    """Drives the real HTTP server over a socket, compressing in-thread."""

    workers = 0

    @classmethod
    def setUpClass(cls):
        cls.server = make_server("127.0.0.1", 0, cls.workers, quiet=True)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server.compressor.close()

    def request(self, path: str, data: bytes = None, ctype: str = "application/octet-stream"):
        """(status, decoded JSON or raw bytes) - HTTP errors are returned, not raised."""
        req = urllib.request.Request(self.base + path, data=data)
        if data is not None:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status, body, kind = resp.status, resp.read(), resp.headers.get_content_type()
        except urllib.error.HTTPError as err:
            status, body, kind = err.code, err.read(), err.headers.get_content_type()
        return status, (json.loads(body) if kind == "application/json" else body)

    def compress(self, data: bytes, **params):
        return self.request("/api/compress?" + urllib.parse.urlencode(params), data)

    def test_serves_the_page(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"<title>imgcompress</title>", body)

    def test_config_lists_presets(self):
        status, cfg = self.request("/api/config")
        self.assertEqual(status, 200)
        self.assertEqual([p["name"] for p in cfg["presets"]], list(PRESETS))
        self.assertEqual(cfg["default_max_bytes"], 50 * 1024)

    def test_compresses_a_jpeg(self):
        src = to_bytes(photo_like(), "JPEG", quality=97)
        status, res = self.compress(src, name="photo.jpg", max_bytes=0)
        self.assertEqual(status, 200, res)
        self.assertEqual(res["output_name"], "photo_compressed.jpg")
        self.assertEqual(res["original_bytes"], len(src))
        self.assertLess(res["compressed_bytes"], len(src))
        self.assertTrue(res["met_target"])
        self.assertFalse(res["size_limited"])

        head, b64 = res["data_uri"].split(",", 1)
        self.assertEqual(head, "data:image/jpg;base64")
        out = base64.b64decode(b64)
        self.assertEqual(len(out), res["compressed_bytes"])
        self.assertEqual(Image.open(io.BytesIO(out)).size, (res["width"], res["height"]))

    def test_ceiling_downscales_to_fit(self):
        src = to_bytes(photo_like(1600, 1200), "JPEG", quality=97)
        status, res = self.compress(src, name="big.jpg", max_bytes=20 * 1024)
        self.assertEqual(status, 200, res)
        self.assertTrue(res["size_limited"])
        self.assertLessEqual(res["compressed_bytes"], 20 * 1024)
        self.assertLess(res["width"], 1600)
        self.assertIsNone(res["ssim_low"])  # guards set aside, so not reported

    def test_format_auto_turns_photo_png_into_jpeg(self):
        src = to_bytes(photo_like(), "PNG")
        status, res = self.compress(src, name="shot.png", format="auto", max_bytes=0)
        self.assertEqual(status, 200, res)
        self.assertEqual(res["format"], "jpeg")
        self.assertEqual(res["output_name"], "shot_compressed.jpg")

    def test_directory_part_of_name_is_dropped(self):
        status, res = self.compress(to_bytes(flat_ui()), name="../../etc/ui.png")
        self.assertEqual(status, 200, res)
        self.assertEqual(res["name"], "ui.png")
        self.assertEqual(res["output_name"], "ui_compressed.png")

    def test_not_an_image_is_422(self):
        status, res = self.compress(b"definitely not an image", name="x.png")
        self.assertEqual(status, 422)
        self.assertIn("x.png is not an image", res["error"])

    def test_bad_parameters_are_400(self):
        src = to_bytes(flat_ui())
        for params in ({"preset": "ultra"}, {"format": "gif"},
                       {"max_bytes": "500"}, {"max_bytes": "lots"}, {"max_side": "4"}):
            with self.subTest(params=params):
                status, res = self.compress(src, **params)
                self.assertEqual(status, 400)
                self.assertIn("error", res)

    def test_simple_content_type_is_refused(self):
        # text/plain is what a cross-site form could send without a preflight.
        status, res = self.request("/api/compress", to_bytes(flat_ui()), "text/plain")
        self.assertEqual(status, 415)

    def test_empty_upload_is_400(self):
        status, _ = self.compress(b"")
        self.assertEqual(status, 400)

    def test_unknown_path_is_404(self):
        self.assertEqual(self.request("/nope")[0], 404)

    def test_options_from_query(self):
        opts, max_bytes = options_from_query({"preset": ["small"], "format": ["png"],
                                              "max_bytes": ["0"], "max_side": ["800"]})
        self.assertEqual(opts.target_ssim, PRESETS["small"])
        self.assertEqual(opts.out_format, "png")
        self.assertEqual(opts.max_side, 800)
        self.assertEqual(max_bytes, 0)

        opts, max_bytes = options_from_query({})
        self.assertEqual(opts.target_ssim, PRESETS["high"])
        self.assertEqual(max_bytes, 50 * 1024)
        self.assertIsNone(opts.max_side)


class TestWebProcessPool(unittest.TestCase):
    """The default server path: jobs pickled out to worker processes."""

    def test_round_trip_through_pool(self):
        server = make_server("127.0.0.1", 0, 2, quiet=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            src = to_bytes(photo_like(), "JPEG", quality=97)
            url = f"http://127.0.0.1:{server.server_port}/api/compress?name=p.jpg&max_bytes=0"
            req = urllib.request.Request(url, data=src, headers={"Content-Type": "image/jpeg"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                res = json.loads(resp.read())
            self.assertLess(res["compressed_bytes"], len(src))
        finally:
            server.shutdown()
            server.server_close()
            server.compressor.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
