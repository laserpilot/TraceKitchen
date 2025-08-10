"""SVG export utilities for pen plotter optimization."""

from typing import List, Tuple, Dict, Any, Optional
import svgwrite
from svgwrite import Drawing
import numpy as np


class SVGExporter:
    """Handles SVG file generation optimized for pen plotters."""
    
    def __init__(self, width: float = 420, height: float = 297, units: str = "mm"):
        """Initialize SVG exporter.
        
        Args:
            width: Canvas width in specified units
            height: Canvas height in specified units  
            units: Units for dimensions ("mm", "px", "in")
        """
        self.width = width
        self.height = height
        self.units = units
    
    def export_paths(self, 
                    paths: List[List[Tuple[float, float]]], 
                    filename: str,
                    stroke_width: float = 0.5,
                    stroke_color: str = "black",
                    canvas_size: Optional[Tuple[float, float]] = None,
                    scaling_mode: str = "fit") -> None:
        """Export paths to SVG file with proper artboard scaling.
        
        Args:
            paths: List of paths, each path is list of (x, y) coordinates
            filename: Output SVG filename
            stroke_width: Line width in mm
            stroke_color: Stroke color
            canvas_size: Optional (width, height) override for canvas
            scaling_mode: How to scale paths ('fit', 'fill', 'center')
        """
        if canvas_size:
            width, height = canvas_size
        else:
            width, height = self.width, self.height
        
        # Scale paths to fit artboard
        if paths:
            paths = self._scale_paths_to_artboard(paths, width, height, scaling_mode)
        
        # Create SVG drawing
        dwg = svgwrite.Drawing(
            filename,
            size=(f"{width}{self.units}", f"{height}{self.units}"),
            viewBox=f"0 0 {width} {height}"
        )
        
        # Add title and description for pen plotters (if supported)
        try:
            dwg.add(dwg.title("OptiTrace - Pen Plotter Paths"))
            dwg.add(dwg.desc("Vectorized paths optimized for single-stroke pen plotting"))
        except AttributeError:
            # Some versions of svgwrite may not support title/desc
            pass
        
        # Create main group for paths
        path_group = dwg.g(id="paths")
        path_group.attribs["fill"] = "none"
        path_group.attribs["stroke"] = stroke_color
        
        # Always use millimeter units for consistent sizing
        path_group.attribs["stroke-width"] = f"{stroke_width}mm"
            
        path_group.attribs["stroke-linecap"] = "round"
        path_group.attribs["stroke-linejoin"] = "round"
        
        # Add each path
        for i, path in enumerate(paths):
            if len(path) < 2:
                continue
                
            # Convert path to SVG path string
            path_string = self._path_to_svg_string(path)
            
            # Create path element
            svg_path = dwg.path(
                d=path_string,
                id=f"path_{i}",
                **{"class": "plotter-path"}
            )
            
            path_group.add(svg_path)
        
        dwg.add(path_group)
        dwg.save()
    
    def export_grouped_paths(self,
                           grouped_paths: Dict[str, List[List[Tuple[float, float]]]],
                           filename: str,
                           colors: Optional[Dict[str, str]] = None,
                           stroke_widths: Optional[Dict[str, float]] = None,
                           stroke_analysis: Optional[Dict[str, Any]] = None) -> None:
        """Export paths grouped by categories (e.g., stroke weights).
        
        Args:
            grouped_paths: Dictionary mapping group names to path lists
            filename: Output SVG filename
            colors: Optional color mapping for each group
            stroke_widths: Optional stroke width mapping for each group
            stroke_analysis: Optional stroke analysis results for metadata
        """
        dwg = svgwrite.Drawing(
            filename,
            size=(f"{self.width}{self.units}", f"{self.height}{self.units}"),
            viewBox=f"0 0 {self.width} {self.height}"
        )
        
        # Default colors and stroke widths
        default_colors = ["black", "blue", "red", "green", "purple", "orange"]
        default_widths = [0.3, 0.5, 0.7, 1.0]
        
        # If stroke analysis is provided, use intelligent stroke width assignment
        if stroke_analysis and not stroke_widths:
            stroke_widths = self._assign_stroke_widths_from_analysis(
                grouped_paths, stroke_analysis)
        elif not stroke_widths:
            stroke_widths = {}
        
        try:
            dwg.add(dwg.title("OptiTrace - Multi-Pen Plotter Paths"))
            
            # Create detailed description with plotter instructions
            desc_text = self._generate_plotter_description(grouped_paths, stroke_analysis)
            dwg.add(dwg.desc(desc_text))
        except AttributeError:
            pass
        
        # Create group for each category
        for i, (group_name, paths) in enumerate(grouped_paths.items()):
            # Determine color and stroke width
            color = colors.get(group_name, default_colors[i % len(default_colors)]) if colors else default_colors[i % len(default_colors)]
            stroke_width = stroke_widths.get(group_name, default_widths[i % len(default_widths)]) if stroke_widths else default_widths[i % len(default_widths)]
            
            # Create group with enhanced plotter metadata
            group = dwg.g(id=f"group_{group_name}")
            group.attribs["fill"] = "none"
            group.attribs["stroke"] = color
            group.attribs["stroke-width"] = f"{stroke_width}mm"
            group.attribs["stroke-linecap"] = "round"
            group.attribs["stroke-linejoin"] = "round"
            
            # Add plotter-specific metadata
            group.attribs["data-pen-size"] = f"{stroke_width}mm"
            group.attribs["data-layer-name"] = group_name
            group.attribs["data-path-count"] = str(len(paths))
            group.attribs["data-plotter-layer"] = f"pen_{i+1}"
            
            # Add paths to group
            for j, path in enumerate(paths):
                if len(path) < 2:
                    continue
                    
                path_string = self._path_to_svg_string(path)
                svg_path = dwg.path(
                    d=path_string,
                    id=f"{group_name}_path_{j}",
                    **{"class": f"plotter-{group_name}"}
                )
                group.add(svg_path)
            
            dwg.add(group)
        
        dwg.save()
    
    def _generate_plotter_description(self, grouped_paths: Dict[str, List[List[Tuple[float, float]]]], 
                                    stroke_analysis: Optional[Dict[str, Any]] = None) -> str:
        """Generate detailed description with plotter instructions."""
        desc_parts = ["Paths grouped by stroke weight for multi-pen plotting"]
        
        total_paths = sum(len(group_paths) for group_paths in grouped_paths.values())
        desc_parts.append(f"Total paths: {total_paths}")
        desc_parts.append(f"Layers: {len(grouped_paths)}")
        
        # Add layer details
        desc_parts.append("\\nLayer assignments:")
        for i, (group_name, group_paths) in enumerate(grouped_paths.items()):
            path_count = len(group_paths)
            total_points = sum(len(path) for path in group_paths)
            desc_parts.append(f"- Pen {i+1} ({group_name}): {path_count} paths, {total_points} points")
        
        # Add stroke analysis details if available
        if stroke_analysis:
            stats = stroke_analysis.get("statistics", {})
            thickness_stats = stats.get("thickness_stats", {})
            if thickness_stats:
                min_thick = thickness_stats.get("min", 0)
                max_thick = thickness_stats.get("max", 0)
                desc_parts.append(f"\\nStroke analysis: {min_thick:.1f}-{max_thick:.1f}px thickness range")
        
        # Add plotter instructions
        desc_parts.append("\\nPlotter instructions:")
        desc_parts.append("- Each layer corresponds to a different pen")
        desc_parts.append("- Process layers in order for optimal pen changes")
        desc_parts.append("- Stroke widths indicate recommended pen sizes")
        
        return "\\n".join(desc_parts)
    
    def _path_to_svg_string(self, path: List[Tuple[float, float]]) -> str:
        """Convert coordinate path to SVG path string.
        
        Args:
            path: List of (x, y) coordinates
            
        Returns:
            SVG path string
        """
        if not path:
            return ""
        
        # Start with move command
        path_parts = [f"M {path[0][0]:.3f},{path[0][1]:.3f}"]
        
        # Add line commands for remaining points
        for x, y in path[1:]:
            path_parts.append(f"L {x:.3f},{y:.3f}")
        
        return " ".join(path_parts)
    
    def get_path_stats(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Get statistics about the paths for optimization.
        
        Args:
            paths: List of paths
            
        Returns:
            Dictionary with path statistics
        """
        if not paths:
            return {
                "total_paths": 0,
                "total_points": 0,
                "total_length": 0.0,
                "avg_path_length": 0.0,
                "bbox": (0, 0, 0, 0)
            }
        
        total_paths = len(paths)
        total_points = sum(len(path) for path in paths)
        total_length = 0.0
        
        all_x = []
        all_y = []
        
        # Calculate total length and collect coordinates
        for path in paths:
            if len(path) < 2:
                continue
                
            path_length = 0.0
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                path_length += np.sqrt(dx*dx + dy*dy)
            
            total_length += path_length
            
            for x, y in path:
                all_x.append(x)
                all_y.append(y)
        
        # Calculate bounding box
        if all_x and all_y:
            bbox = (min(all_x), min(all_y), max(all_x), max(all_y))
        else:
            bbox = (0, 0, 0, 0)
        
        return {
            "total_paths": total_paths,
            "total_points": total_points,
            "total_length": total_length,
            "avg_path_length": total_length / total_paths if total_paths > 0 else 0.0,
            "bbox": bbox
        }
    
    def _assign_stroke_widths_from_analysis(self, 
                                          grouped_paths: Dict[str, List[List[Tuple[float, float]]]], 
                                          stroke_analysis: Dict[str, Any]) -> Dict[str, float]:
        """Assign stroke widths based on thickness analysis results.
        
        Args:
            grouped_paths: Dictionary of grouped paths
            stroke_analysis: Stroke analysis results
            
        Returns:
            Dictionary mapping group names to stroke widths in mm
        """
        stroke_widths = {}
        
        # Standard pen sizes in mm
        pen_sizes = [0.3, 0.5, 0.7, 1.0]
        
        # Get thickness statistics
        thickness_stats = stroke_analysis.get("statistics", {}).get("thickness_stats", {})
        min_thickness = thickness_stats.get("min", 1.0)
        max_thickness = thickness_stats.get("max", 5.0)
        thickness_range = max_thickness - min_thickness
        
        # Sort groups by their average thickness (if we can infer it from name)
        group_names = list(grouped_paths.keys())
        
        # Try to infer thickness order from group names
        def thickness_order_key(name: str) -> int:
            name_lower = name.lower()
            if "thin" in name_lower:
                return 0
            elif "medium" in name_lower:
                return 1
            elif "thick" in name_lower:
                return 2
            elif "group_0" in name_lower or name_lower.endswith("_0"):
                return 0
            elif "group_1" in name_lower or name_lower.endswith("_1"):
                return 1
            elif "group_2" in name_lower or name_lower.endswith("_2"):
                return 2
            else:
                return 999  # Unknown, put at end
        
        sorted_groups = sorted(group_names, key=thickness_order_key)
        
        # Assign pen sizes based on position in sorted list
        for i, group_name in enumerate(sorted_groups):
            if i < len(pen_sizes):
                stroke_widths[group_name] = pen_sizes[i]
            else:
                # For extra groups, use the largest pen size
                stroke_widths[group_name] = pen_sizes[-1]
        
        return stroke_widths
    
    def _scale_paths_to_artboard(self, 
                                paths: List[List[Tuple[float, float]]], 
                                artboard_width: float, 
                                artboard_height: float,
                                scaling_mode: str = "fit") -> List[List[Tuple[float, float]]]:
        """Scale paths to fit within the artboard bounds.
        
        Args:
            paths: List of paths to scale
            artboard_width: Target artboard width
            artboard_height: Target artboard height  
            scaling_mode: How to scale ('fit', 'fill', 'center')
            
        Returns:
            Scaled paths
        """
        if not paths:
            return paths
        
        # Find bounding box of all paths
        all_x = []
        all_y = []
        
        for path in paths:
            for x, y in path:
                all_x.append(x)
                all_y.append(y)
        
        if not all_x or not all_y:
            return paths
        
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        
        content_width = max_x - min_x
        content_height = max_y - min_y
        
        if content_width == 0 or content_height == 0:
            return paths
        
        # Apply scaling based on mode
        if scaling_mode.lower().startswith("fit"):
            # Fit to artboard maintaining aspect ratio
            scale_x = artboard_width / content_width
            scale_y = artboard_height / content_height
            scale = min(scale_x, scale_y)  # Use smaller scale to fit completely
            
            # Center the scaled content
            scaled_width = content_width * scale
            scaled_height = content_height * scale
            offset_x = (artboard_width - scaled_width) / 2
            offset_y = (artboard_height - scaled_height) / 2
            
        elif scaling_mode.lower().startswith("fill"):
            # Fill artboard, may crop content
            scale_x = artboard_width / content_width
            scale_y = artboard_height / content_height
            scale = max(scale_x, scale_y)  # Use larger scale to fill completely
            
            # Center the scaled content (may extend beyond artboard)
            scaled_width = content_width * scale
            scaled_height = content_height * scale
            offset_x = (artboard_width - scaled_width) / 2
            offset_y = (artboard_height - scaled_height) / 2
            
        else:  # center without scaling
            scale = 1.0
            offset_x = (artboard_width - content_width) / 2
            offset_y = (artboard_height - content_height) / 2
        
        # Apply transformation to all paths
        scaled_paths = []
        for path in paths:
            scaled_path = []
            for x, y in path:
                # Translate to origin, scale, then translate to final position
                new_x = (x - min_x) * scale + offset_x
                new_y = (y - min_y) * scale + offset_y
                scaled_path.append((new_x, new_y))
            scaled_paths.append(scaled_path)
        
        return scaled_paths