# Warli Grammar Analyzer

## What it is

The Warli Grammar Analyzer measures the visual structure of Warli-style images
using classical computer vision. It detects geometric shapes, measures how much
of the image is covered by foreground content, analyzes how that content is
distributed spatially, and estimates structural complexity through edge density.

"Grammar" here refers to recurring visual characteristics — geometric figures,
line work, foreground/background arrangement — not language grammar, symbolic
meaning, or artistic rules.

**This tool makes no claim about cultural meaning, artistic authenticity, or
quality.** It operates entirely at the pixel level.

---

## What it measures

### Candidate shape detection

Contours are found in the foreground mask and approximated as polygons using the
Douglas-Peucker algorithm. Each contour is classified by its approximated vertex
count and circularity ratio (4πA / P²):

| Label | Criterion |
|---|---|
| **Circle** | Circularity ≥ threshold (default 0.75) |
| **Triangle** | Exactly 3 approximated vertices |
| **Quadrilateral** | Exactly 4 approximated vertices |
| **Other polygon** | 5 or more vertices (or below circularity threshold) |

These are **candidate geometric shapes only**. A detected triangle is not assumed
to be a human figure. A circle is not assumed to be a drum or the sun. The labels
carry no cultural or symbolic meaning.

### Foreground occupancy

Percentage of image pixels classified as foreground after Otsu thresholding
(optionally adaptive), Gaussian blur, and light morphological opening/closing.
Polarity (dark-on-light vs. light-on-dark) is detected automatically from the
image border and the resulting binary mask.

A higher occupancy value means more of the canvas is covered by darker or
lighter content relative to the background — it does not indicate better or more
complex artwork.

### Edge density

Fraction of pixels detected as edges by the Canny detector (default thresholds
50/150). A higher value indicates more structural complexity — more lines,
boundaries, and fine detail — not higher artistic quality.

### Spatial distribution grid

The image is divided into a 3×3 grid. Each cell shows the foreground occupancy
of that region. This describes *where* content is concentrated in the frame. No
layout is considered better or worse than another.

---

## What it does not measure

- Cultural meaning, symbolic content, or narrative
- Artistic quality or technical skill
- Whether shapes correspond to specific Warli motifs (humans, animals, trees,
  drums, the sun, etc.)
- Conformance to traditional Warli painting conventions
- Color relationships or palette

---

## Pipeline

```
Input image (any format)
        │
        ▼
   to_uint8_rgb()          → resize to 256×256 uint8 RGB
        │
        ▼
  segment_foreground()     → Otsu (or adaptive) threshold + morph clean
        │                    → binary mask + polarity label
        ├──── foreground_occupancy()   → pixel counts, occupancy %
        ├──── composition_grid()       → 3×3 spatial occupancy array
        │
        ▼
   detect_shapes()         → contour finding, area/perimeter filter,
        │                    polygon approximation, classification
        ▼
     annotate()            → draw contours, bboxes, labels on RGB copy
        │
        ▼
   edge_density()          → Canny edge map, edge pixel ratio
        │
        ▼
  analyze_image() result   → all metrics + images in one dict
```

---

## Configuration (`AnalysisConfig`)

All thresholds are tunable. The defaults work reasonably across a mix of
traditional and modern Warli images.

| Parameter | Default | Effect |
|---|---|---|
| `min_area` | 100 px | Contours smaller than this are ignored |
| `min_perimeter` | 20.0 px | Contours shorter than this are ignored |
| `approx_epsilon` | 0.04 | Contour approximation tolerance (fraction of perimeter) |
| `circularity_threshold` | 0.75 | Minimum circularity ratio to classify as circle |
| `gaussian_kernel` | 5 | Blur kernel size (must be odd) |
| `morph_kernel` | 3 | Morphological operation kernel size |
| `canny_low` | 50 | Canny lower hysteresis threshold |
| `canny_high` | 150 | Canny upper hysteresis threshold |

---

## Usage in the app

1. Upload a Warli image (any tab).
2. Run any model (Autoencoder, VAE, Transformer, Variation Generator) to make
   those outputs available as analysis targets.
3. Navigate to the **📐 Warli Grammar Analyzer** tab.
4. Select the image to analyze from the dropdown.
5. Optionally expand **Advanced settings** to adjust thresholds.
6. Click **Run Analysis**.
7. View the annotated image, binary mask, edge map, shape counts, and
   composition heatmap.
8. Download the annotated image (PNG) or the numeric results (JSON).

Results are cached per (image, config) pair — clicking Run Analysis again on
the same image with the same settings costs nothing.

---

## Module structure

```
features/
  warli_grammar.py          Core CV pipeline
  structural_comparison.py  Heatmap helper and comparison table builder
```

### `warli_grammar.py` — public API

| Function | Description |
|---|---|
| `to_uint8_rgb(image)` | Normalize any image format to 256×256 uint8 RGB |
| `segment_foreground(rgb, method, invert, config)` | Binary foreground mask + polarity |
| `detect_shapes(mask, config)` | List of classified contour dicts |
| `foreground_occupancy(mask)` | Pixel counts and occupancy percentage |
| `composition_grid(mask, rows, cols)` | Per-cell occupancy array |
| `edge_density(rgb, config)` | Canny edge map and edge pixel ratio |
| `annotate(rgb, shapes)` | Draw shapes onto RGB copy |
| `analyze_image(image, config)` | Full pipeline — returns one result dict |

### `structural_comparison.py` — public API

| Function | Description |
|---|---|
| `plot_composition_heatmap(grid, title, ...)` | Matplotlib figure of the 3×3 grid |
| `create_comparison_summary(results_dict)` | Dict suitable for `pd.DataFrame` |

---

## Test results

```
58/58 tests passed

Tests cover:
  1.  to_uint8_rgb: RGB, grayscale, float, PIL, RGBA inputs
  2.  Known triangle + circle classified correctly on synthetic image
  3.  Blank black and blank white images return 0 shapes + warning, no crash
  4.  Dark-on-light and light-on-dark give the same shape counts
  5.  Noise speckle below min_area is not counted
  6.  composition_grid returns (3,3); cell mean approximates total occupancy
  7.  analyze_image on 2 test images + 3 training images: all pass, shapes printed
  8.  annotated_image has shape (256,256,3) and dtype uint8
```

Run with:
```bash
python test_warli_grammar.py
```

---

## Known limitations

**1. Segmentation sensitivity**  
Otsu thresholding finds a single global threshold from the image histogram. On
images with uneven lighting, textured backgrounds, or gradients (common in
photo-backgrounds of physical paintings), the threshold may segment incorrectly.
Adaptive thresholding (selectable in Advanced Settings) can help but introduces
its own sensitivity to local contrast.

**2. Candidate shapes vs. actual figures**  
Detected shapes are geometric approximations of foreground blobs. A contour
classified as a triangle does not mean there is a triangular motif in the
painting. Overlapping or touching figures merge into a single contour; fine
stick-figure limbs may not form a closed contour at all. All shape counts
should be read as rough structural indicators, not literal figure counts.

**3. Polarity detection edge cases**  
Automatic polarity detection reads the image border and the binary mask border.
Images with complex or non-uniform borders (decorative frames, photo borders,
gradients) may be mis-classified. The Advanced Settings panel does not currently
expose a manual override in the UI; to override programmatically, pass
`invert=True` or `invert=False` to `segment_foreground()` directly.

**4. Coloured Warli paintings**  
Traditional Warli paintings use white on a mud-coloured background. Modern and
commercial variants use colour fills, outlines on orange or red backgrounds (as
in the test images here), or digital colouring. The grayscale conversion
collapses colour information, which can cause coloured foreground blobs and
coloured backgrounds to be treated identically by the thresholder.

**5. 256×256 resolution**  
Images are resized to 256×256 for consistency with the ML model pipeline. Fine
detail (thin lines, small decorative dots) may be lost or merged at this
resolution, reducing shape count accuracy.

**6. Small reference dataset**  
The dataset contains approximately 97 training images and 4 test images. Any
statistics derived from these images are exploratory observations, not
statistically reliable benchmarks.

**7. No deep learning — by design**  
This module uses only OpenCV and NumPy. It has no semantic understanding of
Warli motifs. It cannot distinguish a human figure from a tree, or a drum from
a circle. This is intentional: the tool measures *structural* properties only.

---

## Dependencies added

`opencv-python-headless` was already present in `requirements.txt`. No new
dependencies are required for this feature.

---

## Disclaimer

Warli art is a living cultural tradition with deep symbolic, narrative, and
social significance. This tool measures pixel-level geometric properties of
images. It does not interpret, evaluate, or judge Warli artwork in any cultural
or artistic sense. All metric values are purely computational.
