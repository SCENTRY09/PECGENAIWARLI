"""
Test suite for features/warli_grammar.py

Covers:
  1. to_uint8_rgb for RGB, grayscale, float, PIL, RGBA inputs
  2. Known triangle + circle classified correctly
  3. Blank black and blank white images return zero counts + warning, no crash
  4. Dark-on-light and light-on-dark give the same shape counts (polarity handling)
  5. Speckle noise below min_area is not counted
  6. composition_grid returns (3,3) and cell mean approximates total occupancy
  7. analyze_image runs on real dataset images without error
  8. Annotated image has same (256,256,3) size as pipeline output and is uint8
"""

import sys
import os
import numpy as np
import cv2
from PIL import Image

# ---------------------------------------------------------------------------
# Project root on sys.path regardless of cwd
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from features.warli_grammar import (
    to_uint8_rgb,
    segment_foreground,
    detect_shapes,
    foreground_occupancy,
    composition_grid,
    analyze_image,
    AnalysisConfig,
)

# ---------------------------------------------------------------------------
# Simple pass/fail tracker
# ---------------------------------------------------------------------------
_results = []

def check(label, condition, detail=""):
    tag = "[PASS]" if condition else "[FAIL]"
    print(f"{tag}  {label}" + (f"  ({detail})" if detail else ""))
    _results.append((label, condition))
    return condition


# ---------------------------------------------------------------------------
# Synthetic image builders
# ---------------------------------------------------------------------------

def _white(h=256, w=256):
    return np.ones((h, w, 3), dtype=np.uint8) * 255

def _black(h=256, w=256):
    return np.zeros((h, w, 3), dtype=np.uint8)

def _make_dark_circle_on_white(cx=128, cy=128, r=55):
    img = _white()
    cv2.circle(img, (cx, cy), r, (10, 10, 10), -1)
    return img

def _make_triangle_and_circle_on_white():
    """
    Large, well-separated triangle (top-left quadrant) + circle (bottom-right
    quadrant) on white.  The 80+ px gap prevents morphological closing from
    bridging them.  Both blobs are well above min_area=200.
    """
    img = _white()
    # Triangle: confined to top-left quadrant (x<120, y<120)
    pts = np.array([[20, 10], [5, 110], [110, 110]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (10, 10, 10))
    # Circle: bottom-right quadrant (cx=200, cy=200) — >80 px from triangle
    cv2.circle(img, (200, 200), 50, (10, 10, 10), -1)
    return img

def _invert(img):
    return 255 - img

def _make_speckle():
    """Single-pixel dots — survive blur poorly, should stay below min_area."""
    img = _white()
    # Paint 2x2 blocks (4 px each) — still far below min_area=200
    for cx, cy in [(10, 10), (50, 50), (200, 200), (150, 30)]:
        img[cy:cy+2, cx:cx+2] = [0, 0, 0]
    return img


# ===========================================================================
# TEST 1 — to_uint8_rgb: various input formats
# ===========================================================================
print("\n=== Test 1: to_uint8_rgb input formats ===")

# 1a. Already uint8 RGB 256x256
_out = to_uint8_rgb(np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8))
check("1a uint8 RGB shape",  _out.shape == (256, 256, 3), str(_out.shape))
check("1a uint8 RGB dtype",  _out.dtype == np.uint8,      str(_out.dtype))

# 1b. Non-square image is resized to 256x256
_out = to_uint8_rgb(np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8))
check("1b resize to 256x256", _out.shape == (256, 256, 3), str(_out.shape))

# 1c. Grayscale 2-D array
_out = to_uint8_rgb(np.random.randint(0, 256, (256, 256), dtype=np.uint8))
check("1c grayscale shape",   _out.shape == (256, 256, 3), str(_out.shape))
check("1c grayscale dtype",   _out.dtype == np.uint8,      str(_out.dtype))

# 1d. Float [0, 1]
_flt = np.random.rand(256, 256, 3).astype(np.float32)
_out = to_uint8_rgb(_flt)
check("1d float shape",   _out.shape == (256, 256, 3), str(_out.shape))
check("1d float dtype",   _out.dtype == np.uint8,      str(_out.dtype))
check("1d float range",   int(_out.min()) >= 0 and int(_out.max()) <= 255,
      f"[{_out.min()}, {_out.max()}]")

# 1e. PIL Image
_pil = Image.fromarray(_make_dark_circle_on_white())
_out = to_uint8_rgb(_pil)
check("1e PIL shape",   _out.shape == (256, 256, 3), str(_out.shape))
check("1e PIL dtype",   _out.dtype == np.uint8,      str(_out.dtype))

# 1f. RGBA — alpha channel is dropped
_rgba = np.random.randint(0, 256, (256, 256, 4), dtype=np.uint8)
_out = to_uint8_rgb(_rgba)
check("1f RGBA->RGB shape", _out.shape == (256, 256, 3), str(_out.shape))


# ===========================================================================
# TEST 2 — Known triangle + circle are classified correctly
# ===========================================================================
print("\n=== Test 2: Known triangle + circle classification ===")

# Config: generous min_area, no morphological bridging (morph_kernel=1)
_cfg2 = AnalysisConfig(min_area=200, min_perimeter=40,
                       circularity_threshold=0.75, approx_epsilon=0.04,
                       morph_kernel=1)
_img2 = _make_triangle_and_circle_on_white()
_mask2, _pol2 = segment_foreground(_img2, config=_cfg2)
_shapes2 = detect_shapes(_mask2, config=_cfg2)
_classes2 = [s["class"] for s in _shapes2]

check("2a triangle present",       "triangle" in _classes2,     str(_classes2))
check("2b circle present",         "circle"   in _classes2,     str(_classes2))
check("2c polarity dark-on-light", _pol2 == "dark-on-light",   _pol2)
check("2d exactly 2 shapes",       len(_shapes2) == 2,         str(len(_shapes2)))


# ===========================================================================
# TEST 3 — Blank images: zero counts, warning, no crash
# ===========================================================================
print("\n=== Test 3: Blank images are safe ===")

for _lbl3, _canvas3 in [("black", _black()), ("white", _white())]:
    try:
        _r3 = analyze_image(_canvas3)
        _total3 = (_r3["triangle_count"] + _r3["quadrilateral_count"]
                   + _r3["circle_count"] + _r3["other_polygon_count"])
        check(f"3 {_lbl3} no crash",        True)
        check(f"3 {_lbl3} zero shape count", _total3 == 0, str(_total3))
        check(f"3 {_lbl3} warning present",  len(_r3["warnings"]) > 0,
              str(_r3["warnings"]))
    except Exception as _e3:
        check(f"3 {_lbl3} no crash", False, str(_e3))
        check(f"3 {_lbl3} zero shape count", False)
        check(f"3 {_lbl3} warning present",  False)


# ===========================================================================
# TEST 4 — Polarity: dark-on-light and light-on-dark give same shape counts
# ===========================================================================
print("\n=== Test 4: Polarity handling ===")

_img4_dol = _make_triangle_and_circle_on_white()
_img4_lod = _invert(_img4_dol)

_r4_dol = analyze_image(_img4_dol, config=_cfg2)
_r4_lod = analyze_image(_img4_lod, config=_cfg2)

check("4a dol polarity",   _r4_dol["polarity"] == "dark-on-light", _r4_dol["polarity"])
check("4b lod polarity",   _r4_lod["polarity"] == "light-on-dark", _r4_lod["polarity"])

_total4_dol = (_r4_dol["triangle_count"] + _r4_dol["quadrilateral_count"]
               + _r4_dol["circle_count"] + _r4_dol["other_polygon_count"])
_total4_lod = (_r4_lod["triangle_count"] + _r4_lod["quadrilateral_count"]
               + _r4_lod["circle_count"] + _r4_lod["other_polygon_count"])

check("4c same total count",    _total4_dol == _total4_lod,
      f"dol={_total4_dol} lod={_total4_lod}")
check("4d same triangle count", _r4_dol["triangle_count"] == _r4_lod["triangle_count"],
      f"{_r4_dol['triangle_count']} vs {_r4_lod['triangle_count']}")
check("4e same circle count",   _r4_dol["circle_count"] == _r4_lod["circle_count"],
      f"{_r4_dol['circle_count']} vs {_r4_lod['circle_count']}")


# ===========================================================================
# TEST 5 — Speckle below min_area is not counted
# ===========================================================================
print("\n=== Test 5: Speckle below min_area is filtered ===")

# min_area=200 is far above any 2x2 blob that could survive morphological ops
_cfg5 = AnalysisConfig(min_area=200, min_perimeter=40)
_r5 = analyze_image(_make_speckle(), config=_cfg5)
_total5 = (_r5["triangle_count"] + _r5["quadrilateral_count"]
           + _r5["circle_count"] + _r5["other_polygon_count"])
check("5 speckle zero count", _total5 == 0, str(_total5))


# ===========================================================================
# TEST 6 — composition_grid: shape, range, cell-mean consistency
# ===========================================================================
print("\n=== Test 6: composition_grid ===")

_mask6, _ = segment_foreground(_img4_dol, config=_cfg2)
_grid6 = composition_grid(_mask6, rows=3, cols=3)

check("6a grid shape (3,3)",   _grid6.shape == (3, 3), str(_grid6.shape))
check("6b values in [0,100]",
      float(_grid6.min()) >= 0.0 and float(_grid6.max()) <= 100.0,
      f"[{_grid6.min():.1f}, {_grid6.max():.1f}]")

# Mean of 9 cell values should approximate overall foreground occupancy (within 5 pp)
_occ6   = foreground_occupancy(_mask6)["occupancy_percent"]
_gmean6 = float(_grid6.mean())
check("6c grid mean approx total occ",
      abs(_gmean6 - _occ6) < 5.0,
      f"grid_mean={_gmean6:.2f}  total={_occ6:.2f}")


# ===========================================================================
# TEST 7 — Real dataset images
# ===========================================================================
print("\n=== Test 7: Real dataset images ===")

_to_scan = []
for _ddir, _nlimit in [
    (os.path.join(ROOT, "dataset", "test"),         2),
    (os.path.join(ROOT, "dataset", "warli_train"),  3),
]:
    if os.path.isdir(_ddir):
        _files = sorted([
            os.path.join(_ddir, f) for f in os.listdir(_ddir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])[:_nlimit]
        _to_scan.extend(_files)

for _fpath in _to_scan:
    _fn = os.path.basename(_fpath)
    try:
        _r7 = analyze_image(np.array(Image.open(_fpath).convert("RGB")))
        check(f"7 {_fn} no crash",        True)
        check(f"7 {_fn} annotated (256,256,3)",
              _r7["annotated_image"].shape == (256, 256, 3),
              str(_r7["annotated_image"].shape))
        check(f"7 {_fn} annotated uint8",
              _r7["annotated_image"].dtype == np.uint8,
              str(_r7["annotated_image"].dtype))
        check(f"7 {_fn} mask (256,256)",
              _r7["binary_mask"].shape == (256, 256),
              str(_r7["binary_mask"].shape))
        check(f"7 {_fn} polarity valid",
              _r7["polarity"] in ("dark-on-light", "light-on-dark"),
              _r7["polarity"])
        print(f"       tri={_r7['triangle_count']}  quad={_r7['quadrilateral_count']}  "
              f"circ={_r7['circle_count']}  other={_r7['other_polygon_count']}  "
              f"occ={_r7['foreground_occupancy']['occupancy_percent']:.1f}%  "
              f"edge={_r7['edge_density']:.2f}%  polarity={_r7['polarity']}")
    except Exception as _e7:
        check(f"7 {_fn} no crash", False, str(_e7))


# ===========================================================================
# TEST 8 — Annotated image: size and dtype
# ===========================================================================
print("\n=== Test 8: annotated_image size and dtype ===")

_r8 = analyze_image(_make_dark_circle_on_white(r=60))
check("8a annotated shape (256,256,3)",
      _r8["annotated_image"].shape == (256, 256, 3), str(_r8["annotated_image"].shape))
check("8b annotated dtype uint8",
      _r8["annotated_image"].dtype == np.uint8,      str(_r8["annotated_image"].dtype))
check("8c annotated not all zeros", _r8["annotated_image"].sum() > 0)


# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "=" * 60)
_passed = sum(1 for _, ok in _results if ok)
_failed = sum(1 for _, ok in _results if not ok)
print(f"Results: {_passed}/{len(_results)} passed,  {_failed} failed")
if _failed:
    print("\nFailed checks:")
    for _lbl, _ok in _results:
        if not _ok:
            print(f"  [FAIL]  {_lbl}")
    print("=" * 60)
    sys.exit(1)
else:
    print("[SUCCESS] ALL TESTS PASSED")
    print("=" * 60)
    sys.exit(0)
