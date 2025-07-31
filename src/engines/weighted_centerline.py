"""Enhanced centerline tracing engine with stroke weight analysis."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from .centerline import CenterlineEngine
from utils.stroke_analysis import StrokeAnalyzer


class WeightedCenterlineEngine(CenterlineEngine):
    """Centerline engine with stroke weight detection and grouping for multi-pen plotting."""
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        base_config = super().get_default_config()
        weight_config = {
            "enable_stroke_analysis": True,
            "clustering_method": "kmeans",  # "kmeans", "threshold"
            "pen_sizes": None,  # List of target pen sizes in pixels, or None for auto-detection
            "thickness_unit": "px",  # "px" or "mm"
            "min_thickness_difference": 1.0,  # Minimum difference to create separate groups
        }
        return {**base_config, **weight_config}
    
    def trace_with_weights(self, image: np.ndarray) -> Dict[str, Any]:
        """Trace image and analyze stroke weights.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary containing:
            - paths: List of all traced paths
            - grouped_paths: Paths grouped by stroke weight
            - stroke_analysis: Detailed analysis results
        """
        # Get configuration with defaults
        config = {**self.get_default_config(), **self.config}
        
        # First, do standard centerline tracing
        paths = self.trace(image)
        
        if not config["enable_stroke_analysis"] or not paths:
            # Return ungrouped results
            return {
                "paths": paths,
                "grouped_paths": {"default": paths},
                "stroke_analysis": {
                    "grouped_paths": {"default": paths},
                    "thickness_map": {},
                    "statistics": {"num_groups": 1, "total_paths": len(paths)}
                }
            }
        
        # Analyze stroke weights
        analyzer = StrokeAnalyzer()
        stroke_analysis = analyzer.analyze_stroke_weights(
            image=image,
            paths=paths,
            pen_sizes=config.get("pen_sizes"),
            clustering_method=config["clustering_method"]
        )
        
        # Filter groups with insufficient thickness difference
        filtered_groups = self._filter_similar_groups(
            stroke_analysis["grouped_paths"],
            stroke_analysis["thickness_map"],
            config["min_thickness_difference"]
        )
        
        # Update analysis with filtered groups
        stroke_analysis["grouped_paths"] = filtered_groups
        stroke_analysis["statistics"]["num_groups"] = len(filtered_groups)
        
        return {
            "paths": paths,
            "grouped_paths": filtered_groups,
            "stroke_analysis": stroke_analysis
        }
    
    def _filter_similar_groups(self, 
                              grouped_paths: Dict[str, List[List[Tuple[float, float]]]], 
                              thickness_map: Dict[int, float],
                              min_difference: float) -> Dict[str, List[List[Tuple[float, float]]]]:
        """Filter out groups with very similar thickness values.
        
        Args:
            grouped_paths: Original grouped paths
            thickness_map: Map of path indices to thickness values
            min_difference: Minimum thickness difference to keep groups separate
            
        Returns:
            Filtered grouped paths
        """
        if len(grouped_paths) <= 1:
            return grouped_paths
        
        # Calculate average thickness for each group
        group_thicknesses = {}
        path_to_group = {}
        
        path_idx = 0
        for group_name, group_paths in grouped_paths.items():
            group_thickness_values = []
            for path in group_paths:
                if path_idx in thickness_map:
                    group_thickness_values.append(thickness_map[path_idx])
                    path_to_group[path_idx] = group_name
                path_idx += 1
            
            if group_thickness_values:
                group_thicknesses[group_name] = np.mean(group_thickness_values)
        
        # Find groups to merge (those with similar thickness)
        groups_to_merge = []
        group_names = list(group_thicknesses.keys())
        
        for i in range(len(group_names)):
            for j in range(i + 1, len(group_names)):
                group1, group2 = group_names[i], group_names[j]
                thickness_diff = abs(group_thicknesses[group1] - group_thicknesses[group2])
                
                if thickness_diff < min_difference:
                    groups_to_merge.append((group1, group2))
        
        # Merge similar groups
        merged_groups = dict(grouped_paths)
        for group1, group2 in groups_to_merge:
            if group1 in merged_groups and group2 in merged_groups:
                # Merge group2 into group1
                merged_groups[group1].extend(merged_groups[group2])
                del merged_groups[group2]
        
        return merged_groups
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine."""
        return {
            "name": self.__class__.__name__,
            "description": "Enhanced centerline tracing with stroke weight analysis for multi-pen plotting",
            "version": "1.0.0"
        }
    
    def suggest_pen_configuration(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image and suggest optimal pen configuration.
        
        Args:
            image: Input image to analyze
            
        Returns:
            Dictionary with pen configuration suggestions
        """
        # Trace with weight analysis
        results = self.trace_with_weights(image)
        stroke_analysis = results["stroke_analysis"]
        
        # Get thickness statistics
        thickness_stats = stroke_analysis["statistics"]["thickness_stats"]
        
        # Suggest pen sizes
        analyzer = StrokeAnalyzer()
        if stroke_analysis["thickness_map"]:
            thickness_values = list(stroke_analysis["thickness_map"].values())
            suggested_pens = analyzer.suggest_pen_sizes(thickness_values, unit="mm")
        else:
            suggested_pens = [0.5]  # Default single pen
        
        return {
            "suggested_pen_sizes": suggested_pens,
            "thickness_range": {
                "min": thickness_stats["min"],
                "max": thickness_stats["max"],
                "mean": thickness_stats["mean"]
            },
            "num_thickness_groups": stroke_analysis["statistics"]["num_groups"],
            "group_info": stroke_analysis["statistics"]["group_stats"]
        }