"""Bezier curve fitting utilities for smooth path generation."""

from typing import List, Tuple, Optional
import numpy as np
from scipy.optimize import minimize
import cv2


class BezierFitter:
    """Fits Bezier curves to traced paths for smoother, plotter-friendly output."""
    
    def __init__(self, max_error: float = 2.0, min_segment_length: float = 10.0):
        """Initialize Bezier fitter.
        
        Args:
            max_error: Maximum allowed fitting error in pixels
            min_segment_length: Minimum segment length to consider for fitting
        """
        self.max_error = max_error
        self.min_segment_length = min_segment_length
    
    def fit_path_to_beziers(self, path: List[Tuple[float, float]], 
                           adaptive: bool = True) -> List[List[Tuple[float, float]]]:
        """Fit a path to a series of Bezier curves.
        
        Args:
            path: Original path as list of (x, y) coordinates
            adaptive: Use adaptive segmentation based on curvature
            
        Returns:
            List of Bezier curve control points (each curve has 4 control points)
        """
        if len(path) < 4:
            return [path]  # Too short for Bezier fitting
        
        # Convert to numpy array for easier manipulation
        points = np.array(path)
        
        if adaptive:
            # Split path into segments based on curvature analysis
            segments = self._adaptive_segmentation(points)
        else:
            # Fixed-size segmentation
            segments = self._fixed_segmentation(points)
        
        bezier_curves = []
        for segment in segments:
            if len(segment) >= 4:
                # Fit cubic Bezier to segment
                control_points = self._fit_cubic_bezier(segment)
                bezier_curves.append(control_points)
            else:
                # Too short for Bezier, keep as-is
                bezier_curves.append(segment.tolist())
        
        return bezier_curves
    
    def _adaptive_segmentation(self, points: np.ndarray) -> List[np.ndarray]:
        """Segment path based on curvature analysis.
        
        Args:
            points: Path points as numpy array
            
        Returns:
            List of path segments
        """
        if len(points) < 6:
            return [points]
        
        # Calculate curvature at each point
        curvatures = self._calculate_curvature(points)
        
        # Find high-curvature points as potential split points
        curvature_threshold = np.percentile(curvatures, 75)  # Top 25% curvature
        split_indices = []
        
        # Also consider points with sudden curvature changes
        curvature_diff = np.abs(np.diff(curvatures))
        diff_threshold = np.percentile(curvature_diff, 80)  # Top 20% changes
        
        for i in range(1, len(points) - 1):
            if (curvatures[i] > curvature_threshold or 
                (i < len(curvature_diff) and curvature_diff[i] > diff_threshold)):
                split_indices.append(i)
        
        # Ensure minimum segment length
        filtered_splits = [0]  # Always start from beginning
        for split_idx in split_indices:
            if split_idx - filtered_splits[-1] >= self.min_segment_length:
                filtered_splits.append(split_idx)
        filtered_splits.append(len(points) - 1)  # Always end at the end
        
        # Create segments
        segments = []
        for i in range(len(filtered_splits) - 1):
            start_idx = filtered_splits[i]
            end_idx = filtered_splits[i + 1] + 1  # Include overlap for continuity
            if end_idx > len(points):
                end_idx = len(points)
            segments.append(points[start_idx:end_idx])
        
        return segments
    
    def _fixed_segmentation(self, points: np.ndarray, segment_size: int = 20) -> List[np.ndarray]:
        """Segment path into fixed-size segments.
        
        Args:
            points: Path points as numpy array
            segment_size: Target segment size
            
        Returns:
            List of path segments
        """
        segments = []
        for i in range(0, len(points), segment_size):
            end_idx = min(i + segment_size, len(points))
            segments.append(points[i:end_idx])
        
        return segments
    
    def _calculate_curvature(self, points: np.ndarray) -> np.ndarray:
        """Calculate curvature at each point along the path.
        
        Args:
            points: Path points as numpy array
            
        Returns:
            Curvature values at each point
        """
        if len(points) < 3:
            return np.zeros(len(points))
        
        # Calculate first and second derivatives using finite differences
        dx = np.gradient(points[:, 0])
        dy = np.gradient(points[:, 1])
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        
        # Curvature formula: |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        numerator = np.abs(dx * ddy - dy * ddx)
        denominator = np.power(dx**2 + dy**2, 1.5)
        
        # Avoid division by zero
        denominator = np.where(denominator == 0, 1e-10, denominator)
        curvature = numerator / denominator
        
        return curvature
    
    def _fit_cubic_bezier(self, points: np.ndarray) -> List[Tuple[float, float]]:
        """Fit a cubic Bezier curve to a set of points.
        
        Args:
            points: Points to fit as numpy array
            
        Returns:
            List of 4 control points for the cubic Bezier curve
        """
        if len(points) < 4:
            # Pad with repeated points if necessary
            while len(points) < 4:
                points = np.vstack([points, points[-1]])
        
        # Start and end points are fixed
        p0 = points[0]
        p3 = points[-1]
        
        # Initial guess for control points based on path direction
        direction_start = self._get_direction_vector(points, start=True)
        direction_end = self._get_direction_vector(points, start=False)
        
        path_length = np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        control_distance = path_length / 3
        
        p1_init = p0 + direction_start * control_distance
        p2_init = p3 - direction_end * control_distance
        
        # Optimize control points to minimize fitting error
        initial_params = np.concatenate([p1_init, p2_init])
        
        def objective(params):
            p1 = params[:2]
            p2 = params[2:]
            control_points = np.array([p0, p1, p2, p3])
            
            # Calculate error between fitted curve and original points
            error = 0
            for i, point in enumerate(points):
                t = i / (len(points) - 1) if len(points) > 1 else 0
                bezier_point = self._evaluate_cubic_bezier(control_points, t)
                error += np.linalg.norm(bezier_point - point)**2
            
            return error / len(points)
        
        # Optimize
        try:
            result = minimize(objective, initial_params, method='L-BFGS-B')
            if result.success:
                p1_opt = result.x[:2]
                p2_opt = result.x[2:]
                return [(float(p0[0]), float(p0[1])),
                       (float(p1_opt[0]), float(p1_opt[1])),
                       (float(p2_opt[0]), float(p2_opt[1])),
                       (float(p3[0]), float(p3[1]))]
        except:
            pass
        
        # Fallback to simple control point placement
        return [(float(p0[0]), float(p0[1])),
               (float(p1_init[0]), float(p1_init[1])),
               (float(p2_init[0]), float(p2_init[1])),
               (float(p3[0]), float(p3[1]))]
    
    def _get_direction_vector(self, points: np.ndarray, start: bool = True) -> np.ndarray:
        """Get direction vector at start or end of path.
        
        Args:
            points: Path points
            start: If True, get direction at start; otherwise at end
            
        Returns:
            Normalized direction vector
        """
        if len(points) < 2:
            return np.array([1.0, 0.0])
        
        if start:
            # Direction from first to second point
            direction = points[1] - points[0]
        else:
            # Direction from second-to-last to last point
            direction = points[-1] - points[-2]
        
        # Normalize
        length = np.linalg.norm(direction)
        if length > 0:
            return direction / length
        else:
            return np.array([1.0, 0.0])
    
    def _evaluate_cubic_bezier(self, control_points: np.ndarray, t: float) -> np.ndarray:
        """Evaluate cubic Bezier curve at parameter t.
        
        Args:
            control_points: 4 control points as numpy array
            t: Parameter value (0 to 1)
            
        Returns:
            Point on the curve
        """
        p0, p1, p2, p3 = control_points
        
        # Cubic Bezier formula
        return ((1-t)**3 * p0 + 
                3*(1-t)**2*t * p1 + 
                3*(1-t)*t**2 * p2 + 
                t**3 * p3)
    
    def bezier_to_path_points(self, control_points: List[Tuple[float, float]], 
                             num_points: int = 50) -> List[Tuple[float, float]]:
        """Convert Bezier control points back to a sampled path.
        
        Args:
            control_points: List of 4 control points
            num_points: Number of points to sample along the curve
            
        Returns:
            Sampled path points
        """
        if len(control_points) != 4:
            return control_points
        
        control_array = np.array(control_points)
        path_points = []
        
        for i in range(num_points):
            t = i / (num_points - 1) if num_points > 1 else 0
            point = self._evaluate_cubic_bezier(control_array, t)
            path_points.append((float(point[0]), float(point[1])))
        
        return path_points
    
    def smooth_all_paths(self, paths: List[List[Tuple[float, float]]]) -> List[List[Tuple[float, float]]]:
        """Apply Bezier smoothing to all paths in a list.
        
        Args:
            paths: List of paths to smooth
            
        Returns:
            List of smoothed paths
        """
        smoothed_paths = []
        
        for path in paths:
            if len(path) < 4:
                smoothed_paths.append(path)  # Too short to smooth
                continue
            
            # Fit Bezier curves to path
            bezier_segments = self.fit_path_to_beziers(path, adaptive=True)
            
            # Convert back to smooth path points
            smooth_path = []
            for segment in bezier_segments:
                if len(segment) == 4:  # Bezier control points
                    segment_points = self.bezier_to_path_points(segment, num_points=20)
                    smooth_path.extend(segment_points)
                else:  # Original points
                    smooth_path.extend(segment)
            
            smoothed_paths.append(smooth_path)
        
        return smoothed_paths