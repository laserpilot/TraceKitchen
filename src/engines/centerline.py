"""Centerline tracing engine using skeletonization and contour detection."""

from typing import List, Dict, Any, Tuple
import numpy as np
from skimage.morphology import skeletonize, thin
from skimage.filters import gaussian
import cv2

from .base import TracingEngine


class CenterlineEngine(TracingEngine):
    """Tracing engine that converts thick lines to centerline vectors using skeletonization."""
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            "smoothing_sigma": 0.8,        # Gaussian smoothing before skeletonization
            "min_path_length": 10,         # Minimum path length in pixels
            "douglas_peucker_epsilon": 1.0, # Path simplification tolerance
            "skeleton_method": "skeletonize", # 'skeletonize' or 'thin'
            "connect_endpoints": True,      # Attempt to connect nearby endpoints
            "endpoint_distance": 5.0       # Maximum distance to connect endpoints
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using centerline extraction.
        
        Args:
            image: Binary image (0=background, 255=foreground)
            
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
            # Use a lower threshold for smoothed binary images
            binary_image = (smoothed > 0.5 * np.max(smoothed)).astype(np.uint8) * 255
        
        # Convert to binary for skeletonization (True/False)
        binary_bool = binary_image > 127
        
        # Apply skeletonization
        if config["skeleton_method"] == "thin":
            skeleton = thin(binary_bool)
        else:
            skeleton = skeletonize(binary_bool)
        
        # Convert back to uint8
        skeleton_image = (skeleton * 255).astype(np.uint8)
        
        # Extract paths from skeleton
        paths = self._extract_paths_from_skeleton(skeleton_image, config)
        
        # Filter by minimum length
        paths = [path for path in paths if len(path) >= config["min_path_length"]]
        
        # Simplify paths using Douglas-Peucker algorithm
        if config["douglas_peucker_epsilon"] > 0:
            paths = [self._simplify_path(path, config["douglas_peucker_epsilon"]) 
                    for path in paths]
        
        # Connect nearby endpoints if requested
        if config["connect_endpoints"]:
            paths = self._connect_endpoints(paths, config["endpoint_distance"])
        
        return paths
    
    def _extract_paths_from_skeleton(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract continuous paths from skeletonized image."""
        paths = []
        
        # Find connected components in skeleton
        num_labels, labels = cv2.connectedComponents(skeleton)
        
        for label in range(1, num_labels):  # Skip background (label 0)
            # Get pixels for this component
            component_mask = (labels == label)
            
            # Extract ordered path from skeleton pixels
            component_path = self._trace_skeleton_component(component_mask)
            if component_path and len(component_path) >= 2:
                paths.append(component_path)
        
        return paths
    
    def _trace_skeleton_component(self, component_mask: np.ndarray) -> List[Tuple[float, float]]:
        """Trace a path through skeleton pixels in a connected component."""
        # Get all skeleton pixels
        skeleton_pixels = np.where(component_mask)
        if len(skeleton_pixels[0]) == 0:
            return []
        
        # Convert to list of (y, x) coordinates
        pixels = list(zip(skeleton_pixels[0], skeleton_pixels[1]))
        
        if len(pixels) == 1:
            # Single pixel - return as minimal path
            y, x = pixels[0]
            return [(float(x), float(y))]
        
        # Find endpoints (pixels with only one neighbor)
        endpoints = []
        for y, x in pixels:
            neighbor_count = 0
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in pixels:
                        neighbor_count += 1
            
            if neighbor_count == 1:
                endpoints.append((y, x))
        
        # If no clear endpoints, start from any pixel
        if not endpoints:
            start = pixels[0]
        else:
            start = endpoints[0]
        
        # Trace path from start point
        path = [start]
        visited = {start}
        current = start
        
        while True:
            # Find next unvisited neighbor
            next_pixel = None
            cy, cx = current
            
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if (ny, nx) in pixels and (ny, nx) not in visited:
                        next_pixel = (ny, nx)
                        break
                if next_pixel:
                    break
            
            if not next_pixel:
                break
                
            path.append(next_pixel)
            visited.add(next_pixel)
            current = next_pixel
        
        # Convert to (x, y) coordinates and return
        return [(float(x), float(y)) for y, x in path]
    
    def _simplify_path(self, path: List[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
        """Simplify path using Douglas-Peucker algorithm."""
        if len(path) < 3:
            return path
        
        # Convert to numpy array for OpenCV
        points = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
        
        # Apply Douglas-Peucker simplification
        simplified = cv2.approxPolyDP(points, epsilon, closed=False)
        
        # Convert back to list of tuples
        if simplified.shape[0] == 0:
            return path  # Return original if simplification failed
        
        # Handle different possible shapes from approxPolyDP
        if len(simplified.shape) == 3:
            # Shape is (n, 1, 2) - standard case
            return [(float(point[0][0]), float(point[0][1])) for point in simplified]
        else:
            # Shape is (n, 2) - flattened case
            return [(float(point[0]), float(point[1])) for point in simplified]
    
    def _connect_endpoints(self, paths: List[List[Tuple[float, float]]], max_distance: float) -> List[List[Tuple[float, float]]]:
        """Connect nearby endpoints of different paths."""
        if len(paths) < 2:
            return paths
        
        # Find all endpoints
        endpoints = []
        for i, path in enumerate(paths):
            if len(path) >= 2:
                endpoints.append((i, 0, path[0]))   # Start of path
                endpoints.append((i, -1, path[-1])) # End of path
        
        # Find connections
        connections = []
        used_endpoints = set()
        
        for i, (path_i, pos_i, point_i) in enumerate(endpoints):
            if i in used_endpoints:
                continue
                
            for j, (path_j, pos_j, point_j) in enumerate(endpoints[i+1:], i+1):
                if j in used_endpoints or path_i == path_j:
                    continue
                
                # Calculate distance
                distance = np.sqrt((point_i[0] - point_j[0])**2 + (point_i[1] - point_j[1])**2)
                
                if distance <= max_distance:
                    connections.append((i, j, path_i, pos_i, path_j, pos_j))
                    used_endpoints.add(i)
                    used_endpoints.add(j)
                    break
        
        # Apply connections by merging paths
        merged_paths = list(paths)
        path_mapping = {i: i for i in range(len(paths))}
        
        for _, _, path_i, pos_i, path_j, pos_j in connections:
            # Get current path indices after previous merges
            actual_i = path_mapping.get(path_i, path_i)
            actual_j = path_mapping.get(path_j, path_j)
            
            if actual_i >= len(merged_paths) or actual_j >= len(merged_paths):
                continue
                
            path_a = merged_paths[actual_i]
            path_b = merged_paths[actual_j]
            
            if not path_a or not path_b:
                continue
            
            # Merge paths based on endpoint positions
            if pos_i == 0 and pos_j == 0:
                # Connect start to start - reverse one path
                merged = list(reversed(path_a)) + path_b
            elif pos_i == 0 and pos_j == -1:
                # Connect start to end
                merged = path_b + path_a
            elif pos_i == -1 and pos_j == 0:
                # Connect end to start
                merged = path_a + path_b
            else:  # pos_i == -1 and pos_j == -1
                # Connect end to end - reverse one path
                merged = path_a + list(reversed(path_b))
            
            # Replace first path with merged result, mark second as empty
            merged_paths[actual_i] = merged
            merged_paths[actual_j] = []
            
            # Update mapping for any future references to path_j
            for k in path_mapping:
                if path_mapping[k] == actual_j:
                    path_mapping[k] = actual_i
        
        # Filter out empty paths
        return [path for path in merged_paths if path]