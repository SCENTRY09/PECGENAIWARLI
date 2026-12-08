"""
Structural Comparison Helper for Warli Grammar Analysis

Provides visualization tools for comparing composition grids across images.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from typing import Optional

# Use non-interactive backend for server environments
matplotlib.use('Agg')


def plot_composition_heatmap(
    grid: np.ndarray,
    title: str = "Composition Grid",
    cmap: str = "YlOrRd",
    figsize: tuple = (6, 5)
) -> plt.Figure:
    """
    Create a heatmap visualization of the composition grid.
    
    Args:
        grid: 2D numpy array (typically 3x3) with occupancy percentages
        title: Plot title
        cmap: Matplotlib colormap name
        figsize: Figure size (width, height) in inches
        
    Returns:
        Matplotlib Figure object (use with st.pyplot and close afterwards)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Occupancy (%)', rotation=270, labelpad=20)
    
    # Annotate cells with values
    rows, cols = grid.shape
    for i in range(rows):
        for j in range(cols):
            text = ax.text(
                j, i, f'{grid[i, j]:.1f}',
                ha="center", va="center",
                color="white" if grid[i, j] > 50 else "black",
                fontsize=10, fontweight='bold'
            )
    
    # Set labels
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    ax.set_xticklabels([f'Col {j+1}' for j in range(cols)])
    ax.set_yticklabels([f'Row {i+1}' for i in range(rows)])
    
    # Title
    ax.set_title(title, fontsize=12, fontweight='bold', pad=15)
    
    # Remove ticks
    ax.tick_params(which='both', length=0)
    
    # Grid lines
    for i in range(rows + 1):
        ax.axhline(i - 0.5, color='white', linewidth=2)
    for j in range(cols + 1):
        ax.axvline(j - 0.5, color='white', linewidth=2)
    
    plt.tight_layout()
    
    return fig


def create_comparison_summary(
    results_dict: dict,
    metric_names: Optional[list] = None
) -> dict:
    """
    Create a summary table comparing multiple analyzed images.
    
    Args:
        results_dict: Dictionary mapping image names to analysis results
        metric_names: List of metric keys to include (defaults to main metrics)
        
    Returns:
        Dictionary suitable for pd.DataFrame with comparison data
    """
    if metric_names is None:
        metric_names = [
            'triangle_count',
            'quadrilateral_count',
            'circle_count',
            'foreground_occupancy',
            'edge_density'
        ]
    
    summary = {
        'Image': [],
        'Triangles': [],
        'Quadrilaterals': [],
        'Circles': [],
        'Other Shapes': [],
        'Occupancy (%)': [],
        'Edge Density (%)': []
    }
    
    for img_name, result in results_dict.items():
        summary['Image'].append(img_name)
        summary['Triangles'].append(result.get('triangle_count', 0))
        summary['Quadrilaterals'].append(result.get('quadrilateral_count', 0))
        summary['Circles'].append(result.get('circle_count', 0))
        summary['Other Shapes'].append(result.get('other_polygon_count', 0))
        
        occ = result.get('foreground_occupancy', {})
        summary['Occupancy (%)'].append(occ.get('occupancy_percent', 0.0))
        summary['Edge Density (%)'].append(result.get('edge_density', 0.0))
    
    return summary
