"""Advanced path quality analysis utilities."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
from dataclasses import dataclass


@dataclass
class QualityReport:
    """Comprehensive quality analysis report."""
    overall_score: float
    total_length: float
    num_paths: int
    num_segments: int
    smoothness_score: float
    connectivity_score: float
    coverage_ratio: float
    recommendations: List[str]
    detailed_metrics: Dict[str, Any]


class AdvancedQualityAnalyzer:
    """Advanced quality analyzer for traced paths."""
    
    def __init__(self):
        self.quality_thresholds = {
            'excellent': 0.8,
            'good': 0.6,
            'fair': 0.4,
            'poor': 0.2
        }
    
    def analyze_comprehensive(self, paths: List[List[Tuple[float, float]]], 
                            original_image: Optional[np.ndarray] = None,
                            target_use: str = "pen_plotting") -> QualityReport:
        """Perform comprehensive quality analysis."""
        
        if not paths:
            return QualityReport(
                overall_score=0.0,
                total_length=0.0,
                num_paths=0,
                num_segments=0,
                smoothness_score=0.0,
                connectivity_score=0.0,
                coverage_ratio=0.0,
                recommendations=["No paths found - check preprocessing parameters"],
                detailed_metrics={}
            )
        
        # Calculate all metrics
        basic_metrics = self._calculate_basic_metrics(paths)
        smoothness_metrics = self._calculate_smoothness_metrics(paths)
        connectivity_metrics = self._calculate_connectivity_metrics(paths)
        pen_plotting_metrics = self._calculate_pen_plotting_metrics(paths)
        
        coverage_ratio = 0.0
        if original_image is not None:
            coverage_ratio = self._calculate_coverage_ratio(paths, original_image)
        
        # Calculate overall quality score based on target use
        overall_score = self._calculate_overall_score(
            basic_metrics, smoothness_metrics, connectivity_metrics, 
            pen_plotting_metrics, coverage_ratio, target_use
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            basic_metrics, smoothness_metrics, connectivity_metrics,
            pen_plotting_metrics, coverage_ratio, overall_score
        )
        
        # Combine all detailed metrics
        detailed_metrics = {
            **basic_metrics,
            **smoothness_metrics,
            **connectivity_metrics,
            **pen_plotting_metrics,
            'coverage_ratio': coverage_ratio
        }
        
        return QualityReport(
            overall_score=overall_score,
            total_length=basic_metrics['total_length'],
            num_paths=basic_metrics['num_paths'],
            num_segments=basic_metrics['total_segments'],
            smoothness_score=smoothness_metrics['overall_smoothness'],
            connectivity_score=connectivity_metrics['connectivity_score'],
            coverage_ratio=coverage_ratio,
            recommendations=recommendations,
            detailed_metrics=detailed_metrics
        )
    
    def _calculate_basic_metrics(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Calculate basic path metrics."""
        total_length = 0.0
        total_segments = 0
        path_lengths = []
        segment_counts = []
        
        for path in paths:
            if len(path) < 2:
                continue
            
            path_length = 0.0
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                segment_length = np.sqrt(dx*dx + dy*dy)
                path_length += segment_length
            
            path_lengths.append(path_length)
            segment_counts.append(len(path) - 1)
            total_length += path_length
            total_segments += len(path) - 1
        
        return {
            'num_paths': len(paths),
            'total_length': total_length,
            'total_segments': total_segments,
            'avg_path_length': np.mean(path_lengths) if path_lengths else 0.0,
            'median_path_length': np.median(path_lengths) if path_lengths else 0.0,
            'std_path_length': np.std(path_lengths) if path_lengths else 0.0,
            'min_path_length': np.min(path_lengths) if path_lengths else 0.0,
            'max_path_length': np.max(path_lengths) if path_lengths else 0.0,
            'path_lengths': path_lengths,
            'segment_counts': segment_counts
        }
    
    def _calculate_smoothness_metrics(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Calculate path smoothness metrics."""
        curvatures = []
        direction_changes = []
        
        for path in paths:
            if len(path) < 3:
                continue
            
            path_curvatures = []
            path_direction_changes = []
            
            for i in range(1, len(path) - 1):
                # Calculate curvature using three consecutive points
                p1, p2, p3 = path[i-1], path[i], path[i+1]
                
                # Vectors
                v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
                v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
                
                # Calculate angle between vectors
                v1_norm = np.linalg.norm(v1)
                v2_norm = np.linalg.norm(v2)
                
                if v1_norm > 0 and v2_norm > 0:
                    cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle = np.arccos(cos_angle)
                    curvature = abs(np.pi - angle)  # Deviation from straight line
                    path_curvatures.append(curvature)
                    
                    # Direction change (for pen plotting efficiency)
                    direction_change = angle
                    path_direction_changes.append(direction_change)
            
            curvatures.extend(path_curvatures)
            direction_changes.extend(path_direction_changes)
        
        if not curvatures:
            return {
                'overall_smoothness': 1.0,
                'avg_curvature': 0.0,
                'max_curvature': 0.0,
                'curvature_variance': 0.0,
                'avg_direction_change': 0.0
            }
        
        avg_curvature = np.mean(curvatures)
        overall_smoothness = 1.0 / (1.0 + avg_curvature)  # Higher = smoother
        
        return {
            'overall_smoothness': overall_smoothness,
            'avg_curvature': avg_curvature,
            'max_curvature': np.max(curvatures),
            'curvature_variance': np.var(curvatures),
            'avg_direction_change': np.mean(direction_changes) if direction_changes else 0.0
        }
    
    def _calculate_connectivity_metrics(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Calculate path connectivity metrics."""
        if not paths:
            return {
                'connectivity_score': 0.0,
                'avg_path_length': 0.0,
                'path_fragmentation': 1.0,
                'isolated_segments': 0
            }
        
        total_length = sum(
            sum(np.sqrt((path[i][0] - path[i-1][0])**2 + (path[i][1] - path[i-1][1])**2)
                for i in range(1, len(path))) if len(path) > 1 else 0
            for path in paths
        )
        
        num_paths = len(paths)
        avg_path_length = total_length / num_paths if num_paths > 0 else 0.0
        
        # Connectivity score: fewer, longer paths are better
        # Ideal case would be one long continuous path
        connectivity_score = min(1.0, avg_path_length / max(1, num_paths * 5.0))
        
        # Path fragmentation: measure of how broken up the paths are
        # Lower fragmentation = better connectivity
        path_fragmentation = min(1.0, num_paths / max(1, total_length / 100.0))
        
        # Count very short paths (likely noise or artifacts)
        short_path_threshold = 5.0  # pixels
        isolated_segments = sum(1 for path in paths 
                               if len(path) >= 2 and
                               sum(np.sqrt((path[i][0] - path[i-1][0])**2 + (path[i][1] - path[i-1][1])**2)
                                   for i in range(1, len(path))) < short_path_threshold)
        
        return {
            'connectivity_score': connectivity_score,
            'avg_path_length': avg_path_length,
            'path_fragmentation': path_fragmentation,
            'isolated_segments': isolated_segments
        }
    
    def _calculate_pen_plotting_metrics(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Calculate metrics specific to pen plotting efficiency."""
        if not paths:
            return {
                'pen_lifts': 0,
                'travel_distance': 0.0,
                'plotting_efficiency': 0.0,
                'estimated_plot_time': 0.0
            }
        
        pen_lifts = len(paths) - 1  # Number of times pen needs to lift between paths
        travel_distance = 0.0
        total_drawing_distance = 0.0
        
        # Calculate travel distance between paths
        for i in range(1, len(paths)):
            if paths[i-1] and paths[i]:
                # Distance from end of previous path to start of next path
                end_prev = paths[i-1][-1]
                start_next = paths[i][0]
                travel_dist = np.sqrt((start_next[0] - end_prev[0])**2 + 
                                    (start_next[1] - end_prev[1])**2)
                travel_distance += travel_dist
        
        # Calculate total drawing distance
        for path in paths:
            if len(path) >= 2:
                for i in range(1, len(path)):
                    dx = path[i][0] - path[i-1][0]
                    dy = path[i][1] - path[i-1][1]
                    total_drawing_distance += np.sqrt(dx*dx + dy*dy)
        
        # Plotting efficiency: ratio of drawing to total movement
        total_movement = total_drawing_distance + travel_distance
        plotting_efficiency = total_drawing_distance / total_movement if total_movement > 0 else 0.0
        
        # Rough estimate of plotting time (assuming typical pen plotter speeds)
        # Drawing speed: ~50mm/s, travel speed: ~100mm/s, lift/drop time: ~0.1s per lift
        drawing_time = total_drawing_distance / 50.0  # seconds
        travel_time = travel_distance / 100.0  # seconds
        lift_time = pen_lifts * 0.1  # seconds
        estimated_plot_time = drawing_time + travel_time + lift_time
        
        return {
            'pen_lifts': pen_lifts,
            'travel_distance': travel_distance,
            'plotting_efficiency': plotting_efficiency,
            'estimated_plot_time': estimated_plot_time,
            'total_drawing_distance': total_drawing_distance
        }
    
    def _calculate_coverage_ratio(self, paths: List[List[Tuple[float, float]]], 
                                 original_image: np.ndarray) -> float:
        """Calculate how well paths cover the original image features."""
        if not paths or original_image.size == 0:
            return 0.0
        
        # Create rasterized version of paths
        height, width = original_image.shape[:2]
        path_image = np.zeros((height, width), dtype=np.uint8)
        
        for path in paths:
            if len(path) < 2:
                continue
            
            for i in range(1, len(path)):
                x1, y1 = int(np.clip(path[i-1][0], 0, width-1)), int(np.clip(path[i-1][1], 0, height-1))
                x2, y2 = int(np.clip(path[i][0], 0, width-1)), int(np.clip(path[i][1], 0, height-1))
                cv2.line(path_image, (x1, y1), (x2, y2), 255, 2)  # Slightly thicker line for coverage
        
        # Convert original to grayscale if needed
        if len(original_image.shape) == 3:
            original_gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = original_image
        
        # Calculate coverage
        foreground_pixels = np.sum(original_gray > 127)
        if foreground_pixels == 0:
            return 0.0
        
        # Use morphological operations to account for slight misalignments
        path_dilated = cv2.dilate(path_image, np.ones((3, 3), np.uint8), iterations=1)
        overlap_pixels = np.sum((path_dilated > 0) & (original_gray > 127))
        
        coverage = min(1.0, overlap_pixels / foreground_pixels)
        return coverage
    
    def _calculate_overall_score(self, basic_metrics: Dict, smoothness_metrics: Dict,
                               connectivity_metrics: Dict, pen_plotting_metrics: Dict,
                               coverage_ratio: float, target_use: str) -> float:
        """Calculate overall quality score based on target use."""
        
        if target_use == "pen_plotting":
            # For pen plotting, prioritize connectivity, efficiency, and smoothness
            weights = {
                'length': 0.15,
                'connectivity': 0.30,
                'smoothness': 0.25,
                'efficiency': 0.20,
                'coverage': 0.10
            }
        else:  # general purpose
            weights = {
                'length': 0.20,
                'connectivity': 0.20,
                'smoothness': 0.20,
                'efficiency': 0.15,
                'coverage': 0.25
            }
        
        # Normalize components (0-1 scale)
        length_score = min(1.0, basic_metrics['total_length'] / 1000.0)
        connectivity_score = connectivity_metrics['connectivity_score']
        smoothness_score = smoothness_metrics['overall_smoothness']
        efficiency_score = pen_plotting_metrics['plotting_efficiency']
        coverage_score = coverage_ratio
        
        overall_score = (
            length_score * weights['length'] +
            connectivity_score * weights['connectivity'] +
            smoothness_score * weights['smoothness'] +
            efficiency_score * weights['efficiency'] +
            coverage_score * weights['coverage']
        )
        
        return min(1.0, overall_score)
    
    def _generate_recommendations(self, basic_metrics: Dict, smoothness_metrics: Dict,
                                connectivity_metrics: Dict, pen_plotting_metrics: Dict,
                                coverage_ratio: float, overall_score: float) -> List[str]:
        """Generate actionable recommendations for improving quality."""
        recommendations = []
        
        # Overall assessment
        if overall_score >= self.quality_thresholds['excellent']:
            recommendations.append("✅ Excellent quality! Paths are well-suited for pen plotting.")
        elif overall_score >= self.quality_thresholds['good']:
            recommendations.append("✅ Good quality paths with room for minor improvements.")
        elif overall_score >= self.quality_thresholds['fair']:
            recommendations.append("⚠️ Fair quality - consider parameter adjustments.")
        else:
            recommendations.append("❌ Poor quality - significant improvements needed.")
        
        # Specific recommendations based on metrics
        if basic_metrics['num_paths'] > 50:
            recommendations.append("🔧 Too many path fragments - increase min_path_length or improve connectivity.")
        
        if connectivity_metrics['connectivity_score'] < 0.3:
            recommendations.append("🔧 Poor connectivity - try enabling endpoint connection or reducing fragmentation.")
        
        if smoothness_metrics['overall_smoothness'] < 0.5:
            recommendations.append("🔧 Paths are too jagged - increase smoothing or simplification parameters.")
        
        if pen_plotting_metrics['pen_lifts'] > 20:
            recommendations.append("🔧 Too many pen lifts - enable path connection to reduce plotting time.")
        
        if pen_plotting_metrics['plotting_efficiency'] < 0.7:
            recommendations.append("🔧 Low plotting efficiency - optimize path order or reduce travel distance.")
        
        if coverage_ratio < 0.5:
            recommendations.append("🔧 Low coverage of original features - adjust threshold or preprocessing.")
        
        if basic_metrics['total_length'] < 100:
            recommendations.append("🔧 Very short total path length - check if important features are being lost.")
        
        # Parameter-specific suggestions
        if connectivity_metrics['isolated_segments'] > 5:
            recommendations.append("💡 Many short segments detected - try lowering min_path_length.")
        
        if smoothness_metrics['avg_curvature'] > 1.0:
            recommendations.append("💡 High curvature detected - increase gaussian smoothing or simplification.")
        
        return recommendations
    
    def get_quality_grade(self, score: float) -> str:
        """Get letter grade based on quality score."""
        if score >= self.quality_thresholds['excellent']:
            return "A"
        elif score >= self.quality_thresholds['good']:
            return "B"
        elif score >= self.quality_thresholds['fair']:
            return "C"
        elif score >= self.quality_thresholds['poor']:
            return "D"
        else:
            return "F"
    
    def format_report(self, report: QualityReport) -> str:
        """Format quality report as readable text."""
        grade = self.get_quality_grade(report.overall_score)
        
        text = f"""
🎯 QUALITY ANALYSIS REPORT
========================

Overall Grade: {grade} ({report.overall_score:.2f}/1.00)

📊 BASIC METRICS
- Total Paths: {report.num_paths}
- Total Length: {report.total_length:.1f} pixels
- Total Segments: {report.num_segments}
- Avg Path Length: {report.total_length/max(1,report.num_paths):.1f} pixels

🎨 QUALITY SCORES
- Smoothness: {report.smoothness_score:.2f}/1.00
- Connectivity: {report.connectivity_score:.2f}/1.00
- Coverage: {report.coverage_ratio:.2f}/1.00

🖊️ PEN PLOTTING METRICS
- Pen Lifts: {report.detailed_metrics.get('pen_lifts', 0)}
- Travel Distance: {report.detailed_metrics.get('travel_distance', 0):.1f} pixels
- Plotting Efficiency: {report.detailed_metrics.get('plotting_efficiency', 0):.2f}/1.00
- Est. Plot Time: {report.detailed_metrics.get('estimated_plot_time', 0):.1f}s

💡 RECOMMENDATIONS
"""
        for rec in report.recommendations:
            text += f"  {rec}\n"
        
        return text