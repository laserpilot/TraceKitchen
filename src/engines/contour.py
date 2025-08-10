"""Contour-based tracing engine using OpenCV contour detection."""

from typing import List, Dict, Any, Tuple
import numpy as np
import cv2
from scipy import ndimage
from skimage.filters import gaussian

from .base import TracingEngine


class ContourEngine(TracingEngine):
    """Tracing engine based on OpenCV contour detection for shape outlines."""
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            "contour_mode": "list",  # "external", "list", "ccomp", "tree" - list gets all contours including interior ones
            "contour_method": "simple",  # "none", "simple", "tc89_l1", "tc89_kcos"
            "min_contour_area": 50,  # Minimum contour area in pixels
            "smoothing_sigma": 1.0,  # Gaussian smoothing before contour detection
            "morphology_kernel_size": 3,  # Kernel size for morphological operations
            "apply_closing": True,  # Apply morphological closing to fill gaps
            "apply_opening": True,  # Apply morphological opening to remove noise
            "douglas_peucker_epsilon": 2.0,  # Path simplification tolerance
            "connect_nearby_contours": False,  # Connect nearby contour endpoints (disabled for line drawings)
            "connection_distance": 5.0,  # Maximum distance to connect contours (reduced)
            "outline_only": True,  # Extract only shape outlines (not filled areas)
            "line_drawing_mode": True,  # Optimize for line drawings
            "min_contour_area": 20,  # Smaller minimum area for line drawings
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using contour detection.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of paths as coordinate sequences
        """
        # Get configuration with defaults
        config = {**self.get_default_config(), **self.config}
        
        # Preprocess image
        binary_image = self.preprocess_image(image)
        
        # Apply smoothing if requested
        if config["smoothing_sigma"] > 0:
            smoothed = gaussian(binary_image.astype(float), sigma=config["smoothing_sigma"])
            binary_image = (smoothed > 0.5 * np.max(smoothed)).astype(np.uint8) * 255
        
        # Apply morphological operations
        processed_image = self._apply_morphology(binary_image, config)
        
        # Find contours
        contours = self._find_contours(processed_image, config)
        
        # Convert contours to paths
        paths = self._contours_to_paths(contours, config)
        
        # Filter by minimum area/length
        paths = self._filter_paths(paths, config)
        
        # Simplify paths if requested
        if config["douglas_peucker_epsilon"] > 0:
            paths = [self._simplify_path(path, config["douglas_peucker_epsilon"]) 
                    for path in paths]
        
        # Connect nearby contours if requested
        if config["connect_nearby_contours"]:
            paths = self._connect_nearby_paths(paths, config["connection_distance"])
        
        return paths
    
    def _apply_morphology(self, image: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Apply morphological operations to clean up the image.
        
        Args:
            image: Binary image
            config: Configuration parameters
            
        Returns:
            Processed image
        """
        processed = image.copy()
        kernel_size = config["morphology_kernel_size"]
        
        if kernel_size > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            
            # Apply closing to fill small gaps
            if config["apply_closing"]:
                processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
            
            # Apply opening to remove small noise
            if config["apply_opening"]:
                processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        
        return processed
    
    def _find_contours(self, image: np.ndarray, config: Dict[str, Any]) -> List[np.ndarray]:
        """Find contours in the processed image.
        
        Args:
            image: Processed binary image
            config: Configuration parameters
            
        Returns:
            List of contours
        """
        # Map string parameters to OpenCV constants
        mode_map = {
            "external": cv2.RETR_EXTERNAL,
            "list": cv2.RETR_LIST,
            "ccomp": cv2.RETR_CCOMP,
            "tree": cv2.RETR_TREE
        }
        
        method_map = {
            "none": cv2.CHAIN_APPROX_NONE,
            "simple": cv2.CHAIN_APPROX_SIMPLE,
            "tc89_l1": cv2.CHAIN_APPROX_TC89_L1,
            "tc89_kcos": cv2.CHAIN_APPROX_TC89_KCOS
        }
        
        mode = mode_map.get(config["contour_mode"], cv2.RETR_EXTERNAL)
        method = method_map.get(config["contour_method"], cv2.CHAIN_APPROX_SIMPLE)
        
        # Find contours
        contours, _ = cv2.findContours(image, mode, method)
        
        return contours
    
    def _contours_to_paths(self, contours: List[np.ndarray], config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Convert OpenCV contours to path format.
        
        Args:
            contours: List of OpenCV contours
            config: Configuration parameters
            
        Returns:
            List of paths as coordinate sequences
        """
        paths = []
        
        for contour in contours:
            if len(contour) < 3:  # Need at least 3 points
                continue
            
            # Convert contour format: (n, 1, 2) -> list of (x, y) tuples
            path = [(float(point[0][0]), float(point[0][1])) for point in contour]
            
            # For outline-only mode, ensure path is not closed by removing duplicate endpoint
            if config["outline_only"] and len(path) > 3:
                if self._points_close(path[0], path[-1], threshold=2.0):
                    path = path[:-1]  # Remove duplicate endpoint
            
            paths.append(path)
        
        return paths
    
    def _filter_paths(self, paths: List[List[Tuple[float, float]]], config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Filter paths by minimum area/length criteria.
        
        Args:
            paths: List of paths
            config: Configuration parameters
            
        Returns:
            Filtered list of paths
        """
        filtered_paths = []
        min_area = config.get("min_contour_area", 20)  # Use smaller default for line drawings
        
        for path in paths:
            if len(path) < 3:
                continue
            
            # For line drawing mode, also consider path length
            if config.get("line_drawing_mode", True):
                # Calculate path length for line drawings
                path_length = self._calculate_path_length(path)
                area = self._calculate_path_area(path)
                
                # Accept paths with either sufficient area OR sufficient length
                if area >= min_area or path_length >= min_area * 2:
                    filtered_paths.append(path)
            else:
                # Standard area-based filtering for filled shapes
                area = self._calculate_path_area(path)
                if area >= min_area:
                    filtered_paths.append(path)
        
        return filtered_paths
    
    def _calculate_path_area(self, path: List[Tuple[float, float]]) -> float:
        """Calculate area enclosed by path using shoelace formula.
        
        Args:
            path: List of (x, y) coordinates
            
        Returns:
            Area in square pixels
        """
        if len(path) < 3:
            return 0.0
        
        # Shoelace formula
        area = 0.0
        n = len(path)
        
        for i in range(n):
            j = (i + 1) % n
            area += path[i][0] * path[j][1]
            area -= path[j][0] * path[i][1]
        
        return abs(area) / 2.0
    
    def _calculate_path_length(self, path: List[Tuple[float, float]]) -> float:
        """Calculate total length of path.
        
        Args:
            path: List of (x, y) coordinates
            
        Returns:
            Path length in pixels
        """
        if len(path) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(1, len(path)):
            dx = path[i][0] - path[i-1][0]
            dy = path[i][1] - path[i-1][1]
            total_length += np.sqrt(dx*dx + dy*dy)
        
        return total_length
    
    def _simplify_path(self, path: List[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
        """Simplify path using Douglas-Peucker algorithm.
        
        Args:
            path: Input path
            epsilon: Simplification tolerance
            
        Returns:
            Simplified path
        """
        if len(path) < 3:
            return path
        
        # Convert to numpy array for OpenCV
        points = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
        
        # Apply Douglas-Peucker simplification
        simplified = cv2.approxPolyDP(points, epsilon, closed=False)
        
        # Convert back to list of tuples
        if simplified.shape[0] == 0:
            return path
        
        if len(simplified.shape) == 3:
            return [(float(point[0][0]), float(point[0][1])) for point in simplified]
        else:
            return [(float(point[0]), float(point[1])) for point in simplified]
    
    def _connect_nearby_paths(self, paths: List[List[Tuple[float, float]]], max_distance: float) -> List[List[Tuple[float, float]]]:
        """Connect nearby path endpoints.
        
        Args:
            paths: List of paths
            max_distance: Maximum distance to connect endpoints
            
        Returns:
            List of paths with connections made
        """
        if len(paths) < 2:
            return paths
        
        # Find potential connections
        connections = []
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                path_a, path_b = paths[i], paths[j]
                if not path_a or not path_b:
                    continue
                
                # Check all endpoint combinations
                endpoints_a = [path_a[0], path_a[-1]]
                endpoints_b = [path_b[0], path_b[-1]]
                
                min_dist = float('inf')
                best_connection = None
                
                for idx_a, point_a in enumerate(endpoints_a):
                    for idx_b, point_b in enumerate(endpoints_b):
                        dist = self._point_distance(point_a, point_b)
                        if dist < min_dist and dist <= max_distance:
                            min_dist = dist
                            best_connection = (i, j, idx_a, idx_b, dist)
                
                if best_connection:
                    connections.append(best_connection)
        
        # Sort connections by distance (connect closest first)
        connections.sort(key=lambda x: x[4])
        
        # Apply connections
        merged_paths = list(paths)
        used_paths = set()
        
        for i, j, idx_a, idx_b, dist in connections:
            if i in used_paths or j in used_paths:
                continue
            
            path_a = merged_paths[i]
            path_b = merged_paths[j]
            
            if not path_a or not path_b:
                continue
            
            # Merge paths based on endpoint indices
            if idx_a == 0 and idx_b == 0:
                # Connect start to start - reverse one path
                merged = list(reversed(path_a)) + path_b
            elif idx_a == 0 and idx_b == 1:
                # Connect start to end
                merged = path_b + path_a
            elif idx_a == 1 and idx_b == 0:
                # Connect end to start
                merged = path_a + path_b
            else:  # idx_a == 1 and idx_b == 1
                # Connect end to end - reverse one path
                merged = path_a + list(reversed(path_b))
            
            # Update paths
            merged_paths[i] = merged
            merged_paths[j] = []  # Mark as empty
            used_paths.add(i)
            used_paths.add(j)
        
        # Filter out empty paths
        return [path for path in merged_paths if path]
    
    def _points_close(self, p1: Tuple[float, float], p2: Tuple[float, float], threshold: float) -> bool:
        """Check if two points are close within threshold.
        
        Args:
            p1, p2: Points to compare
            threshold: Distance threshold
            
        Returns:
            True if points are close
        """
        return self._point_distance(p1, p2) <= threshold
    
    def _point_distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points.
        
        Args:
            p1, p2: Points to calculate distance between
            
        Returns:
            Distance between points
        """
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine."""
        return {
            "name": self.__class__.__name__,
            "description": "OpenCV contour-based tracing for shape outlines and boundaries",
            "version": "1.0.0"
        }