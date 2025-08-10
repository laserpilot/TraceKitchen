"""Stroke weight analysis utilities for multi-pen plotting."""

from typing import List, Dict, Tuple, Any, Optional
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from collections import defaultdict
import cv2


class StrokeAnalyzer:
    """Analyzes stroke weights and groups paths by thickness for multi-pen plotting."""
    
    def __init__(self):
        """Initialize stroke analyzer."""
        pass
    
    def analyze_stroke_weights(self, 
                             image: np.ndarray, 
                             paths: List[List[Tuple[float, float]]], 
                             pen_sizes: Optional[List[float]] = None,
                             clustering_method: str = "kmeans") -> Dict[str, Any]:
        """Analyze stroke weights and group paths by thickness.
        
        Args:
            image: Original binary image (before skeletonization)
            paths: List of traced paths
            pen_sizes: Optional list of target pen sizes in pixels
            clustering_method: Method for thickness clustering ("kmeans", "threshold")
            
        Returns:
            Dictionary containing grouped paths and analysis results
        """
        if not paths:
            return {
                "grouped_paths": {},
                "thickness_map": {},
                "statistics": {"num_groups": 0, "total_paths": 0}
            }
        
        # Calculate distance transform to measure thickness
        distance_map = self._calculate_distance_transform(image)
        
        # Measure thickness along each path
        path_thicknesses = []
        for path in paths:
            thickness = self._measure_path_thickness(path, distance_map)
            path_thicknesses.append(thickness)
        
        # Group paths by thickness
        if pen_sizes:
            # Use predefined pen sizes
            groups = self._group_by_pen_sizes(paths, path_thicknesses, pen_sizes)
        else:
            # Use clustering to discover natural thickness groups
            groups = self._group_by_clustering(paths, path_thicknesses, clustering_method)
        
        # Calculate statistics
        statistics = self._calculate_statistics(groups, path_thicknesses)
        
        return {
            "grouped_paths": groups,
            "thickness_map": dict(zip(range(len(paths)), path_thicknesses)),
            "statistics": statistics
        }
    
    def _calculate_distance_transform(self, binary_image: np.ndarray) -> np.ndarray:
        """Calculate distance transform of binary image to measure stroke thickness.
        
        Args:
            binary_image: Binary image with foreground strokes
            
        Returns:
            Distance transform array
        """
        # Ensure binary image is boolean
        binary = binary_image > 127
        
        # Calculate distance transform
        distance = ndimage.distance_transform_edt(binary)
        
        return distance
    
    def _measure_path_thickness(self, 
                               path: List[Tuple[float, float]], 
                               distance_map: np.ndarray) -> float:
        """Measure the thickness along a path using enhanced distance transform analysis.
        
        Args:
            path: List of (x, y) coordinates
            distance_map: Distance transform of the original image
            
        Returns:
            Robust thickness measurement along the path (in pixels)
        """
        if not path:
            return 0.0
        
        thicknesses = []
        height, width = distance_map.shape
        
        # Sample points along the path, skipping endpoints which may be unreliable
        start_idx = max(1, len(path) // 10)  # Skip first 10%
        end_idx = min(len(path) - 1, len(path) - len(path) // 10)  # Skip last 10%
        sample_points = path[start_idx:end_idx] if len(path) > 4 else path
        
        for x, y in sample_points:
            # Convert to integer coordinates and clamp to image bounds
            px = int(np.clip(round(x), 0, width - 1))
            py = int(np.clip(round(y), 0, height - 1))
            
            # Use bilinear interpolation for more accurate thickness measurement
            thickness = self._interpolate_thickness(x, y, distance_map) * 2.0
            if thickness > 0:  # Only include valid measurements
                thicknesses.append(thickness)
        
        if not thicknesses:
            return 0.0
        
        # Use median instead of mean for robustness against outliers
        thicknesses = np.array(thicknesses)
        
        # Filter outliers using IQR method
        q1, q3 = np.percentile(thicknesses, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        filtered_thicknesses = thicknesses[(thicknesses >= lower_bound) & (thicknesses <= upper_bound)]
        
        # Use filtered median, fallback to original if too few samples
        if len(filtered_thicknesses) >= len(thicknesses) * 0.5:
            return float(np.median(filtered_thicknesses))
        else:
            return float(np.median(thicknesses))
    
    def _interpolate_thickness(self, x: float, y: float, distance_map: np.ndarray) -> float:
        """Interpolate thickness value at sub-pixel coordinates.
        
        Args:
            x, y: Sub-pixel coordinates
            distance_map: Distance transform array
            
        Returns:
            Interpolated thickness value
        """
        height, width = distance_map.shape
        
        # Clamp coordinates to valid range
        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)
        
        # Get integer parts and fractional parts
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
        dx, dy = x - x0, y - y0
        
        # Bilinear interpolation
        v00 = distance_map[y0, x0]
        v01 = distance_map[y1, x0] 
        v10 = distance_map[y0, x1]
        v11 = distance_map[y1, x1]
        
        # Interpolate in x direction
        v0 = v00 * (1 - dx) + v10 * dx
        v1 = v01 * (1 - dx) + v11 * dx
        
        # Interpolate in y direction
        return v0 * (1 - dy) + v1 * dy
    
    def _group_by_pen_sizes(self, 
                           paths: List[List[Tuple[float, float]]], 
                           thicknesses: List[float],
                           pen_sizes: List[float]) -> Dict[str, List[List[Tuple[float, float]]]]:
        """Group paths by predefined pen sizes.
        
        Args:
            paths: List of paths
            thicknesses: List of thickness measurements for each path
            pen_sizes: List of target pen sizes in pixels
            
        Returns:
            Dictionary mapping pen size names to path lists
        """
        groups = defaultdict(list)
        pen_sizes_sorted = sorted(pen_sizes)
        
        for path, thickness in zip(paths, thicknesses):
            # Find closest pen size
            closest_pen = min(pen_sizes_sorted, key=lambda p: abs(p - thickness))
            group_name = f"pen_{closest_pen:.1f}px"
            groups[group_name].append(path)
        
        return dict(groups)
    
    def _group_by_clustering(self, 
                           paths: List[List[Tuple[float, float]]], 
                           thicknesses: List[float],
                           method: str = "kmeans") -> Dict[str, List[List[Tuple[float, float]]]]:
        """Group paths using clustering algorithms.
        
        Args:
            paths: List of paths
            thicknesses: List of thickness measurements
            method: Clustering method ("kmeans", "threshold")
            
        Returns:
            Dictionary mapping thickness group names to path lists
        """
        if not thicknesses or len(set(thicknesses)) == 1:
            # All paths have same thickness
            return {"thickness_1": paths}
        
        if method == "kmeans":
            return self._kmeans_clustering(paths, thicknesses)
        elif method == "threshold":
            return self._threshold_clustering(paths, thicknesses)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
    
    def _kmeans_clustering(self, 
                          paths: List[List[Tuple[float, float]]], 
                          thicknesses: List[float]) -> Dict[str, List[List[Tuple[float, float]]]]:
        """Group paths using K-means clustering on thickness values.
        
        Args:
            paths: List of paths
            thicknesses: List of thickness measurements
            
        Returns:
            Dictionary mapping cluster names to path lists
        """
        # Determine optimal number of clusters (2-4 for typical pen plotting)
        thickness_array = np.array(thicknesses).reshape(-1, 1)
        unique_thicknesses = len(set(thicknesses))
        n_clusters = min(max(2, unique_thicknesses // 2), 4)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(thickness_array)
        
        # Group paths by cluster
        groups = defaultdict(list)
        for path, label in zip(paths, labels):
            groups[f"thickness_group_{label}"].append(path)
        
        # Sort groups by average thickness
        sorted_groups = {}
        group_averages = []
        for group_name, group_paths in groups.items():
            group_indices = [i for i, label in enumerate(labels) if f"thickness_group_{label}" == group_name]
            avg_thickness = np.mean([thicknesses[i] for i in group_indices])
            group_averages.append((avg_thickness, group_name, group_paths))
        
        # Rename groups based on thickness order
        group_averages.sort()
        for i, (avg_thickness, old_name, group_paths) in enumerate(group_averages):
            new_name = f"thin" if i == 0 else f"thick" if i == len(group_averages) - 1 else f"medium_{i}"
            sorted_groups[new_name] = group_paths
        
        return sorted_groups
    
    def _threshold_clustering(self, 
                            paths: List[List[Tuple[float, float]]], 
                            thicknesses: List[float]) -> Dict[str, List[List[Tuple[float, float]]]]:
        """Group paths using simple threshold-based clustering.
        
        Args:
            paths: List of paths
            thicknesses: List of thickness measurements
            
        Returns:
            Dictionary mapping thickness categories to path lists
        """
        median_thickness = np.median(thicknesses)
        std_thickness = np.std(thicknesses)
        
        thin_threshold = median_thickness - std_thickness / 2
        thick_threshold = median_thickness + std_thickness / 2
        
        groups = {"thin": [], "medium": [], "thick": []}
        
        for path, thickness in zip(paths, thicknesses):
            if thickness < thin_threshold:
                groups["thin"].append(path)
            elif thickness > thick_threshold:
                groups["thick"].append(path)
            else:
                groups["medium"].append(path)
        
        # Remove empty groups
        return {name: paths for name, paths in groups.items() if paths}
    
    def _calculate_statistics(self, 
                            groups: Dict[str, List[List[Tuple[float, float]]]], 
                            thicknesses: List[float]) -> Dict[str, Any]:
        """Calculate statistics about the thickness analysis.
        
        Args:
            groups: Grouped paths by thickness
            thicknesses: List of all thickness measurements
            
        Returns:
            Dictionary with analysis statistics
        """
        stats = {
            "num_groups": len(groups),
            "total_paths": sum(len(group_paths) for group_paths in groups.values()),
            "thickness_stats": {
                "min": float(np.min(thicknesses)) if thicknesses else 0.0,
                "max": float(np.max(thicknesses)) if thicknesses else 0.0,
                "mean": float(np.mean(thicknesses)) if thicknesses else 0.0,
                "std": float(np.std(thicknesses)) if thicknesses else 0.0
            },
            "group_stats": {}
        }
        
        # Calculate per-group statistics
        for group_name, group_paths in groups.items():
            stats["group_stats"][group_name] = {
                "num_paths": len(group_paths),
                "total_points": sum(len(path) for path in group_paths)
            }
        
        return stats
    
    def suggest_pen_sizes(self, thicknesses: List[float], unit: str = "mm") -> List[float]:
        """Suggest appropriate pen sizes based on thickness analysis.
        
        Args:
            thicknesses: List of measured thicknesses in pixels
            unit: Target unit for pen sizes ("mm", "px")
            
        Returns:
            List of suggested pen sizes
        """
        if not thicknesses:
            return []
        
        # Common pen sizes in mm
        standard_pens_mm = [0.3, 0.5, 0.7, 1.0]
        
        if unit == "px":
            return standard_pens_mm  # Return as-is for pixel units
        
        # For mm, we need to estimate pixel-to-mm conversion
        # This is approximate and would ideally come from image DPI
        min_thickness = min(thicknesses)
        max_thickness = max(thicknesses)
        
        # Suggest pens that span the thickness range
        if max_thickness - min_thickness < 2:
            # Small range - suggest single pen
            return [0.5]
        elif max_thickness - min_thickness < 5:
            # Medium range - suggest 2 pens
            return [0.3, 0.7]
        else:
            # Large range - suggest 3-4 pens
            return [0.3, 0.5, 0.7, 1.0]