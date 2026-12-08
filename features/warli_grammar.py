"""
Warli Grammar Analyzer — Classical Computer Vision Analysis

This module analyzes the visual structure of Warli-style images using
classical computer vision techniques (OpenCV). It measures geometric
characteristics like shapes, composition, and edge density.

"Grammar" refers to recurring visual patterns (geometric figures, lines,
composition), not language or semantic meaning.

IMPORTANT: This analyzer does NOT:
- Judge cultural authenticity or artistic quality
- Understand symbolic meaning or narrative
- Distinguish human figures from geometric shapes
- Provide artistic critique or evaluation
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict
from PIL import Image


@dataclass
class AnalysisConfig:
    """Configuration for analysis thresholds and parameters."""
    min_area: int = 100  # Minimum contour area in pixels
    min_perimeter: float = 20.0  # Minimum contour perimeter
    approx_epsilon: float = 0.04  # Approximation accuracy (fraction of perimeter)
    circularity_threshold: float = 0.75  # Threshold for circle classification
    gaussian_kernel: int = 5  # Gaussian blur kernel size
    morph_kernel: int = 3  # Morphological operation kernel size
    canny_low: int = 50  # Canny edge detection low threshold
    canny_high: int = 150  # Canny edge detection high threshold


def to_uint8_rgb(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """
    Convert input image to uint8 RGB format at 256x256 resolution.
    
    Args:
        image: Input image (PIL Image, RGB, RGBA, grayscale, float [0,1], or uint8)
        
    Returns:
        uint8 RGB array of shape (256, 256, 3)
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure we have a numpy array
    image = np.asarray(image)
    
    # Handle float images in [0, 1]
    if image.dtype in [np.float32, np.float64]:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    # Ensure uint8
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    
    # Handle different channel configurations
    if image.ndim == 2:
        # Grayscale → RGB
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3:
        if image.shape[2] == 4:
            # RGBA → RGB (drop alpha)
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif image.shape[2] == 1:
            # Single channel → RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 3:
            # Already RGB, ensure correct order
            pass
        else:
            raise ValueError(f"Unexpected number of channels: {image.shape[2]}")
    else:
        raise ValueError(f"Unexpected image dimensions: {image.ndim}")
    
    # Resize to 256x256
    if image.shape[:2] != (256, 256):
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
    
    return image


def segment_foreground(
    rgb: np.ndarray,
    method: str = "otsu",
    invert: Optional[bool] = None,
    config: Optional[AnalysisConfig] = None
) -> Tuple[np.ndarray, str]:
    """
    Segment foreground artwork from background.
    
    Args:
        rgb: Input RGB image (256, 256, 3) uint8
        method: Thresholding method ("otsu" or "adaptive")
        invert: Override polarity (None = auto-detect, True = invert, False = don't invert)
        config: Analysis configuration
        
    Returns:
        Tuple of (binary_mask, polarity_used) where:
        - binary_mask: uint8 binary mask (0 or 255)
        - polarity_used: "dark-on-light" or "light-on-dark"
    """
    if config is None:
        config = AnalysisConfig()
    
    # Convert to grayscale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (config.gaussian_kernel, config.gaussian_kernel), 0)
    
    # Threshold
    if method == "otsu":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        raise ValueError(f"Unknown thresholding method: {method}")
    
    # Auto-detect polarity if not specified
    if invert is None:
        # Sample border pixels (outer 10 pixels) in the BINARY mask.
        # If border is mostly white (255) in the mask AND border is bright in gray
        # → Otsu made bright=foreground → the artwork is dark, background is bright
        # → we need to invert so the artwork becomes foreground (white in mask).
        border_rows = np.concatenate([
            binary[:10, :].ravel(),
            binary[-10:, :].ravel(),
            binary[:, :10].ravel(),
            binary[:, -10:].ravel(),
        ])
        border_mask_pct = np.count_nonzero(border_rows) / border_rows.size

        gray_border = np.concatenate([
            gray[:10, :].ravel(),
            gray[-10:, :].ravel(),
            gray[:, :10].ravel(),
            gray[:, -10:].ravel(),
        ])
        gray_border_mean = float(gray_border.mean())

        # If the mask border is mostly foreground (white) AND the image border
        # is bright, the background has been labelled as foreground by Otsu →
        # artwork is dark-on-light → invert so artwork becomes white in mask.
        if border_mask_pct > 0.5 and gray_border_mean > 128:
            invert = True
            polarity = "dark-on-light"
        # If the image border is mostly dark, the background is dark →
        # artwork is light → no inversion needed (or inversion needed if the
        # dark background was labelled as 0 already, check the mask).
        elif gray_border_mean <= 128:
            # Dark background: mask border should already be ~0 (background=black)
            # If it's already 0 in mask, good (light-on-dark, no invert)
            if border_mask_pct < 0.5:
                invert = False
                polarity = "light-on-dark"
            else:
                invert = True
                polarity = "light-on-dark"
        else:
            invert = False
            polarity = "dark-on-light"
    else:
        polarity = "light-on-dark" if invert else "dark-on-light"
    
    # Apply inversion if needed
    if invert:
        binary = cv2.bitwise_not(binary)
    
    # Morphological operations to clean up
    kernel = np.ones((config.morph_kernel, config.morph_kernel), np.uint8)
    # Opening: erosion followed by dilation (removes small noise)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    # Closing: dilation followed by erosion (closes small holes)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    return binary, polarity


def detect_shapes(
    mask: np.ndarray,
    config: Optional[AnalysisConfig] = None
) -> List[Dict]:
    """
    Detect and classify geometric shapes in the binary mask.
    
    Args:
        mask: Binary mask (0 or 255) uint8
        config: Analysis configuration
        
    Returns:
        List of shape dictionaries with:
        - class: "triangle", "quadrilateral", "circle", or "other"
        - contour: OpenCV contour
        - bbox: (x, y, w, h) bounding box
        - area: contour area
        - perimeter: contour perimeter
        - centroid: (cx, cy)
        - vertices: number of approximated vertices
        - circularity: 4π×area / perimeter²
    """
    if config is None:
        config = AnalysisConfig()
    
    # Find contours (external only)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    shapes = []
    
    for contour in contours:
        # Calculate properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Filter by minimum thresholds
        if area < config.min_area or perimeter < config.min_perimeter:
            continue
        
        # Approximate contour
        epsilon = config.approx_epsilon * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        num_vertices = len(approx)
        
        # Calculate circularity
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0
        
        # Classify shape
        if circularity >= config.circularity_threshold:
            shape_class = "circle"
        elif num_vertices == 3:
            shape_class = "triangle"
        elif num_vertices == 4:
            shape_class = "quadrilateral"
        else:
            shape_class = "other"
        
        # Bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Centroid
        M = cv2.moments(contour)
        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        else:
            cx, cy = x + w // 2, y + h // 2
        
        shapes.append({
            'class': shape_class,
            'contour': contour,
            'bbox': (x, y, w, h),
            'area': float(area),
            'perimeter': float(perimeter),
            'centroid': (cx, cy),
            'vertices': num_vertices,
            'circularity': float(circularity)
        })
    
    return shapes


def foreground_occupancy(mask: np.ndarray) -> Dict[str, float]:
    """
    Calculate foreground and background pixel counts and occupancy.
    
    Args:
        mask: Binary mask (0 or 255) uint8
        
    Returns:
        Dictionary with foreground_pixels, background_pixels, occupancy_percent
    """
    total_pixels = mask.size
    foreground_pixels = np.count_nonzero(mask)
    background_pixels = total_pixels - foreground_pixels
    occupancy_percent = (foreground_pixels / total_pixels) * 100
    
    return {
        'foreground_pixels': int(foreground_pixels),
        'background_pixels': int(background_pixels),
        'occupancy_percent': float(occupancy_percent)
    }


def composition_grid(mask: np.ndarray, rows: int = 3, cols: int = 3) -> np.ndarray:
    """
    Divide image into grid and calculate occupancy per cell.
    
    Args:
        mask: Binary mask (0 or 255) uint8
        rows: Number of grid rows
        cols: Number of grid columns
        
    Returns:
        numpy array of shape (rows, cols) with occupancy percentages
    """
    h, w = mask.shape
    cell_h = h // rows
    cell_w = w // cols
    
    grid = np.zeros((rows, cols), dtype=np.float32)
    
    for i in range(rows):
        for j in range(cols):
            y_start = i * cell_h
            y_end = (i + 1) * cell_h if i < rows - 1 else h
            x_start = j * cell_w
            x_end = (j + 1) * cell_w if j < cols - 1 else w
            
            cell = mask[y_start:y_end, x_start:x_end]
            cell_pixels = cell.size
            cell_foreground = np.count_nonzero(cell)
            
            if cell_pixels > 0:
                grid[i, j] = (cell_foreground / cell_pixels) * 100
    
    return grid


def edge_density(rgb: np.ndarray, config: Optional[AnalysisConfig] = None) -> Dict[str, Union[np.ndarray, float]]:
    """
    Calculate edge density using Canny edge detection.
    
    Args:
        rgb: Input RGB image (256, 256, 3) uint8
        config: Analysis configuration
        
    Returns:
        Dictionary with edge_map (uint8) and edge_density_percent (float)
    """
    if config is None:
        config = AnalysisConfig()
    
    # Convert to grayscale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    
    # Apply Canny edge detection
    edges = cv2.Canny(gray, config.canny_low, config.canny_high)
    
    # Calculate edge pixel ratio
    total_pixels = edges.size
    edge_pixels = np.count_nonzero(edges)
    edge_density_percent = (edge_pixels / total_pixels) * 100
    
    return {
        'edge_map': edges,
        'edge_density_percent': float(edge_density_percent)
    }


def annotate(rgb: np.ndarray, shapes: List[Dict]) -> np.ndarray:
    """
    Draw detected shapes and labels on the image.
    
    Args:
        rgb: Input RGB image (256, 256, 3) uint8
        shapes: List of shape dictionaries from detect_shapes()
        
    Returns:
        Annotated RGB image (256, 256, 3) uint8
    """
    # Create a copy to avoid modifying the original
    annotated = rgb.copy()
    
    # Color map for shape classes (BGR for OpenCV)
    color_map = {
        'triangle': (255, 0, 0),      # Red
        'quadrilateral': (0, 255, 0), # Green
        'circle': (0, 0, 255),        # Blue
        'other': (255, 255, 0)        # Cyan
    }
    
    for shape in shapes:
        shape_class = shape['class']
        contour = shape['contour']
        x, y, w, h = shape['bbox']
        cx, cy = shape['centroid']
        
        # Get color for this shape class
        color = color_map.get(shape_class, (128, 128, 128))
        
        # Draw contour
        cv2.drawContours(annotated, [contour], -1, color, 2)
        
        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 1)
        
        # Draw centroid
        cv2.circle(annotated, (cx, cy), 3, color, -1)
        
        # Add label
        label = shape_class[:4]  # Abbreviated label
        cv2.putText(
            annotated, label, (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
        )
    
    return annotated


def analyze_image(
    image: Union[np.ndarray, Image.Image],
    config: Optional[AnalysisConfig] = None
) -> Dict:
    """
    Run full analysis pipeline on an image.
    
    Args:
        image: Input image (various formats accepted)
        config: Analysis configuration (uses defaults if None)
        
    Returns:
        Dictionary with:
        - triangle_count, quadrilateral_count, circle_count, other_polygon_count
        - foreground_occupancy: dict with pixels and percentage
        - composition_grid: 3x3 array of occupancy percentages
        - edge_density: dict with edge_map and percentage
        - annotated_image: RGB image with detected shapes drawn
        - binary_mask: foreground segmentation mask
        - polarity: "dark-on-light" or "light-on-dark"
        - warnings: list of warning strings
        - shapes: full list of detected shape dictionaries
    """
    if config is None:
        config = AnalysisConfig()
    
    warnings = []
    
    try:
        # Step 1: Convert to standard format
        rgb = to_uint8_rgb(image)
        
        # Step 2: Segment foreground
        mask, polarity = segment_foreground(rgb, method="otsu", config=config)
        
        # Check if image is blank or nearly blank — skip shape detection if so
        foreground_occ = foreground_occupancy(mask)
        is_blank = False
        if foreground_occ['occupancy_percent'] < 1.0:
            warnings.append("Image appears nearly blank (< 1% foreground pixels)")
            is_blank = True
        elif foreground_occ['occupancy_percent'] > 99.0:
            warnings.append("Image appears nearly uniform (> 99% foreground pixels)")
            is_blank = True
        
        # Step 3: Detect shapes (skipped for blank/uniform images)
        shapes = [] if is_blank else detect_shapes(mask, config=config)
        
        if len(shapes) == 0:
            warnings.append("No shapes detected (try adjusting thresholds)")
        
        # Step 4: Count shapes by class
        shape_counts = {
            'triangle': 0,
            'quadrilateral': 0,
            'circle': 0,
            'other': 0
        }
        for shape in shapes:
            shape_counts[shape['class']] += 1
        
        # Step 5: Composition grid
        comp_grid = composition_grid(mask, rows=3, cols=3)
        
        # Step 6: Edge density
        edge_result = edge_density(rgb, config=config)
        
        # Step 7: Annotate
        annotated = annotate(rgb, shapes)
        
        return {
            'triangle_count': shape_counts['triangle'],
            'quadrilateral_count': shape_counts['quadrilateral'],
            'circle_count': shape_counts['circle'],
            'other_polygon_count': shape_counts['other'],
            'foreground_occupancy': foreground_occ,
            'composition_grid': comp_grid,
            'edge_density': edge_result['edge_density_percent'],
            'edge_map': edge_result['edge_map'],
            'annotated_image': annotated,
            'binary_mask': mask,
            'polarity': polarity,
            'warnings': warnings,
            'shapes': shapes,  # Full shape data for advanced use
            'config': asdict(config)
        }
        
    except Exception as e:
        # Return safe defaults on error
        return {
            'triangle_count': 0,
            'quadrilateral_count': 0,
            'circle_count': 0,
            'other_polygon_count': 0,
            'foreground_occupancy': {
                'foreground_pixels': 0,
                'background_pixels': 256 * 256,
                'occupancy_percent': 0.0
            },
            'composition_grid': np.zeros((3, 3), dtype=np.float32),
            'edge_density': 0.0,
            'edge_map': np.zeros((256, 256), dtype=np.uint8),
            'annotated_image': to_uint8_rgb(image) if image is not None else np.zeros((256, 256, 3), dtype=np.uint8),
            'binary_mask': np.zeros((256, 256), dtype=np.uint8),
            'polarity': 'unknown',
            'warnings': [f"Analysis failed: {str(e)}"],
            'shapes': [],
            'config': asdict(config) if config else asdict(AnalysisConfig())
        }
