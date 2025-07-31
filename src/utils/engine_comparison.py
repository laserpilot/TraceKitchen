"""Engine comparison and quality metrics for tracing engines."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import time
from dataclasses import dataclass
from pathlib import Path

from engines.base import TracingEngine


@dataclass
class EngineMetrics:
    """Metrics for evaluating tracing engine performance."""
    engine_name: str
    processing_time: float
    num_paths: int
    total_points: int
    total_length: float
    avg_path_length: float
    path_complexity: float  # Average points per unit length
    bbox_area: float
    coverage_ratio: float  # Ratio of traced area to image area
    smoothness_score: float  # Measure of path smoothness
    efficiency_score: float  # Points per unit length (lower is better)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "engine_name": self.engine_name,
            "processing_time": self.processing_time,
            "num_paths": self.num_paths,
            "total_points": self.total_points,
            "total_length": self.total_length,
            "avg_path_length": self.avg_path_length,
            "path_complexity": self.path_complexity,
            "bbox_area": self.bbox_area,
            "coverage_ratio": self.coverage_ratio,
            "smoothness_score": self.smoothness_score,
            "efficiency_score": self.efficiency_score
        }


class EngineComparator:
    """Compare different tracing engines and provide quality metrics."""
    
    def __init__(self):
        """Initialize engine comparator."""
        pass
    
    def compare_engines(self, 
                       engines: List[TracingEngine], 
                       image: np.ndarray,
                       image_name: str = "test_image") -> Dict[str, EngineMetrics]:
        """Compare multiple engines on the same image.
        
        Args:
            engines: List of tracing engines to compare
            image: Input image to trace
            image_name: Name for the test image
            
        Returns:
            Dictionary mapping engine names to their metrics
        """
        results = {}
        
        for engine in engines:
            try:
                metrics = self.evaluate_engine(engine, image)
                results[engine.__class__.__name__] = metrics
            except Exception as e:
                print(f"Warning: Engine {engine.__class__.__name__} failed: {e}")
                continue
        
        return results
    
    def evaluate_engine(self, engine: TracingEngine, image: np.ndarray) -> EngineMetrics:
        """Evaluate a single engine's performance on an image.
        
        Args:
            engine: Tracing engine to evaluate
            image: Input image
            
        Returns:
            Engine performance metrics
        """
        # Measure processing time
        start_time = time.time()
        paths = engine.trace(image)
        processing_time = time.time() - start_time
        
        # Calculate basic metrics
        num_paths = len(paths)
        total_points = sum(len(path) for path in paths)
        
        if not paths:
            # Return zero metrics for failed tracing
            return EngineMetrics(
                engine_name=engine.__class__.__name__,
                processing_time=processing_time,
                num_paths=0,
                total_points=0,
                total_length=0.0,
                avg_path_length=0.0,
                path_complexity=0.0,
                bbox_area=0.0,
                coverage_ratio=0.0,
                smoothness_score=0.0,
                efficiency_score=0.0
            )
        
        # Calculate path lengths and bounding box
        total_length = 0.0
        all_x, all_y = [], []
        
        for path in paths:
            if len(path) < 2:
                continue
                
            # Calculate path length
            path_length = 0.0
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                path_length += np.sqrt(dx*dx + dy*dy)
            total_length += path_length
            
            # Collect coordinates for bounding box
            for x, y in path:
                all_x.append(x)
                all_y.append(y)
        
        # Calculate derived metrics
        avg_path_length = total_length / num_paths if num_paths > 0 else 0.0
        path_complexity = total_points / total_length if total_length > 0 else 0.0
        
        # Bounding box area
        if all_x and all_y:
            bbox_area = (max(all_x) - min(all_x)) * (max(all_y) - min(all_y))
        else:
            bbox_area = 0.0
        
        # Coverage ratio (approximation)
        image_area = image.shape[0] * image.shape[1]
        coverage_ratio = bbox_area / image_area if image_area > 0 else 0.0
        
        # Smoothness score (inverse of average direction change)
        smoothness_score = self._calculate_smoothness_score(paths)
        
        # Efficiency score (points per unit length - lower is better for pen plotting)
        efficiency_score = total_points / total_length if total_length > 0 else float('inf')
        
        return EngineMetrics(
            engine_name=engine.__class__.__name__,
            processing_time=processing_time,
            num_paths=num_paths,
            total_points=total_points,
            total_length=total_length,
            avg_path_length=avg_path_length,
            path_complexity=path_complexity,
            bbox_area=bbox_area,
            coverage_ratio=coverage_ratio,
            smoothness_score=smoothness_score,
            efficiency_score=efficiency_score
        )
    
    def _calculate_smoothness_score(self, paths: List[List[Tuple[float, float]]]) -> float:
        """Calculate smoothness score based on direction changes in paths.
        
        Args:
            paths: List of traced paths
            
        Returns:
            Smoothness score (higher is smoother)
        """
        if not paths:
            return 0.0
        
        total_angle_changes = 0.0
        total_segments = 0
        
        for path in paths:
            if len(path) < 3:
                continue
            
            angle_changes = 0.0
            segments = 0
            
            for i in range(2, len(path)):
                # Calculate angle change at each point
                p1, p2, p3 = path[i-2], path[i-1], path[i]
                
                # Vectors
                v1 = (p2[0] - p1[0], p2[1] - p1[1])
                v2 = (p3[0] - p2[0], p3[1] - p2[1])
                
                # Skip zero-length segments
                len1 = np.sqrt(v1[0]**2 + v1[1]**2)
                len2 = np.sqrt(v2[0]**2 + v2[1]**2)
                if len1 == 0 or len2 == 0:
                    continue
                
                # Normalize vectors
                v1_norm = (v1[0]/len1, v1[1]/len1)
                v2_norm = (v2[0]/len2, v2[1]/len2)
                
                # Calculate angle change
                dot_product = v1_norm[0]*v2_norm[0] + v1_norm[1]*v2_norm[1]
                dot_product = np.clip(dot_product, -1.0, 1.0)
                angle_change = np.arccos(dot_product)
                
                angle_changes += angle_change
                segments += 1
            
            if segments > 0:
                total_angle_changes += angle_changes / segments
                total_segments += 1
        
        if total_segments == 0:
            return 0.0
        
        # Return inverse of average angle change (higher score = smoother)
        avg_angle_change = total_angle_changes / total_segments
        return 1.0 / (1.0 + avg_angle_change)
    
    def analyze_image_characteristics(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image characteristics to suggest optimal engines.
        
        Args:
            image: Input image to analyze
            
        Returns:
            Dictionary with image analysis and engine recommendations
        """
        # Convert to binary if needed
        if len(image.shape) == 3:
            gray = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
        else:
            gray = image.copy()
        
        binary = (gray > 127).astype(np.uint8) * 255
        
        # Basic statistics
        total_pixels = binary.shape[0] * binary.shape[1]
        foreground_pixels = np.sum(binary > 0)
        foreground_ratio = foreground_pixels / total_pixels
        
        # Analyze connected components
        import cv2
        num_labels, labels = cv2.connectedComponents(binary)
        num_components = num_labels - 1  # Subtract background
        
        # Analyze shapes vs lines using aspect ratios
        component_stats = []
        for label in range(1, num_labels):
            component_mask = (labels == label)
            if np.sum(component_mask) < 10:  # Skip very small components
                continue
                
            # Get bounding box
            y_coords, x_coords = np.where(component_mask)
            if len(y_coords) == 0:
                continue
                
            width = x_coords.max() - x_coords.min() + 1
            height = y_coords.max() - y_coords.min() + 1
            aspect_ratio = max(width, height) / max(min(width, height), 1)
            area = np.sum(component_mask)
            
            component_stats.append({
                'area': area,
                'aspect_ratio': aspect_ratio,
                'width': width,
                'height': height
            })
        
        # Classify image type
        image_type = self._classify_image_type(component_stats, foreground_ratio)
        
        # Recommend engines
        engine_recommendations = self._recommend_engines(image_type, component_stats)
        
        return {
            'total_pixels': total_pixels,
            'foreground_pixels': foreground_pixels,
            'foreground_ratio': foreground_ratio,
            'num_components': num_components,
            'component_stats': component_stats,
            'image_type': image_type,
            'recommended_engines': engine_recommendations
        }
    
    def _classify_image_type(self, component_stats: List[Dict], foreground_ratio: float) -> str:
        """Classify image type based on component statistics.
        
        Args:
            component_stats: Statistics for connected components
            foreground_ratio: Ratio of foreground to total pixels
            
        Returns:
            Image type classification
        """
        if not component_stats:
            return "empty"
        
        # Calculate average aspect ratio
        avg_aspect_ratio = np.mean([cs['aspect_ratio'] for cs in component_stats])
        
        # Count linear vs filled components
        linear_components = sum(1 for cs in component_stats if cs['aspect_ratio'] > 5)
        filled_components = sum(1 for cs in component_stats if cs['aspect_ratio'] <= 3)
        
        # Classify based on characteristics
        if avg_aspect_ratio > 8:
            return "line_art"
        elif foreground_ratio > 0.3:
            return "filled_shapes"
        elif linear_components > filled_components * 2:
            return "sketch"
        elif filled_components > linear_components:
            return "shapes"
        else:
            return "mixed"
    
    def _recommend_engines(self, image_type: str, component_stats: List[Dict]) -> List[str]:
        """Recommend engines based on image type.
        
        Args:
            image_type: Classified image type
            component_stats: Component statistics
            
        Returns:
            List of recommended engine names in order of preference
        """
        recommendations = {
            "line_art": ["CenterlineEngine", "ContourEngine", "PotraceEngine"],
            "filled_shapes": ["PotraceEngine", "ContourEngine", "CenterlineEngine"],
            "sketch": ["CenterlineEngine", "ContourEngine", "PotraceEngine"],
            "shapes": ["ContourEngine", "PotraceEngine", "CenterlineEngine"],
            "mixed": ["ContourEngine", "CenterlineEngine", "PotraceEngine"],
            "empty": ["CenterlineEngine"]
        }
        
        return recommendations.get(image_type, ["CenterlineEngine", "ContourEngine"])
    
    def generate_comparison_report(self, 
                                 results: Dict[str, EngineMetrics],
                                 image_analysis: Optional[Dict[str, Any]] = None) -> str:
        """Generate a human-readable comparison report.
        
        Args:
            results: Engine comparison results
            image_analysis: Optional image analysis results
            
        Returns:
            Formatted comparison report
        """
        report = ["Engine Comparison Report", "=" * 25, ""]
        
        if image_analysis:
            report.extend([
                "Image Analysis:",
                f"  Type: {image_analysis['image_type']}",
                f"  Components: {image_analysis['num_components']}",
                f"  Foreground ratio: {image_analysis['foreground_ratio']:.1%}",
                f"  Recommended engines: {', '.join(image_analysis['recommended_engines'])}",
                ""
            ])
        
        if not results:
            report.append("No engine results to compare.")
            return "\n".join(report)
        
        # Sort engines by overall performance (combination of factors)
        sorted_engines = sorted(results.items(), 
                              key=lambda x: self._calculate_overall_score(x[1]),
                              reverse=True)
        
        report.extend([
            "Engine Performance:",
            "-" * 20
        ])
        
        for i, (engine_name, metrics) in enumerate(sorted_engines):
            rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
            
            report.extend([
                f"{rank} {engine_name}:",
                f"  Processing time: {metrics.processing_time:.3f}s",
                f"  Paths: {metrics.num_paths}, Points: {metrics.total_points}",
                f"  Total length: {metrics.total_length:.1f}px",
                f"  Efficiency: {metrics.efficiency_score:.2f} pts/px",
                f"  Smoothness: {metrics.smoothness_score:.3f}",
                f"  Coverage: {metrics.coverage_ratio:.1%}",
                ""
            ])
        
        # Add recommendations
        best_engine = sorted_engines[0][0] if sorted_engines else "None"
        report.extend([
            "Recommendations:",
            f"  Best overall: {best_engine}",
            f"  Fastest: {min(results.items(), key=lambda x: x[1].processing_time)[0]}",
            f"  Most efficient: {min(results.items(), key=lambda x: x[1].efficiency_score)[0]}",
            f"  Smoothest: {max(results.items(), key=lambda x: x[1].smoothness_score)[0]}"
        ])
        
        return "\n".join(report)
    
    def _calculate_overall_score(self, metrics: EngineMetrics) -> float:
        """Calculate overall performance score for ranking engines.
        
        Args:
            metrics: Engine metrics
            
        Returns:
            Overall performance score (higher is better)
        """
        if metrics.total_length == 0:
            return 0.0
        
        # Weighted combination of factors
        # Higher smoothness and coverage are better
        # Lower efficiency score (fewer points per length) is better for pen plotting
        # Faster processing is better
        
        smoothness_weight = 0.3
        efficiency_weight = 0.3  # Invert since lower is better
        coverage_weight = 0.2
        speed_weight = 0.2
        
        # Normalize efficiency score (invert and scale)
        efficiency_score = 1.0 / (1.0 + metrics.efficiency_score)
        
        # Normalize speed score (invert time)
        speed_score = 1.0 / (1.0 + metrics.processing_time)
        
        overall_score = (
            smoothness_weight * metrics.smoothness_score +
            efficiency_weight * efficiency_score +
            coverage_weight * metrics.coverage_ratio +
            speed_weight * speed_score
        )
        
        return overall_score