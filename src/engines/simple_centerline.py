"""Simple centerline tracing engine with minimal processing for complex line drawings."""

from typing import List, Dict, Any, Tuple
import numpy as np
from skimage.morphology import skeletonize
import cv2

# Graph-based skeleton analysis for efficient path extraction
try:
    import sknw
    SKNW_AVAILABLE = True
except ImportError:
    SKNW_AVAILABLE = False

from .base import TracingEngine


class SimpleCenterlineEngine(TracingEngine):
    """Simple centerline tracing with minimal processing to avoid spurious connections."""
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            # Basic processing only
            "smoothing_sigma": 0.0,        # No smoothing to preserve line separation
            "min_path_length": 5,          # Lower minimum to capture short line segments
            "douglas_peucker_epsilon": 0.5, # Minimal simplification
            "connect_endpoints": False,     # Never connect endpoints automatically
            "max_dimension": 2048,         # Downsample very large images
            
            # Simple thresholding
            "threshold": 127,              # Simple fixed threshold
            "auto_threshold": True,        # Use automatic threshold selection
            
            # Noise reduction
            "remove_small_components": True,
            "min_component_size": 3,       # Remove very small noise
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using simple centerline extraction.
        
        Args:
            image: Binary image (0=background, 255=foreground)
            
        Returns:
            List of paths as coordinate sequences
        """
        import time
        start_time = time.time()
        
        # Get configuration with defaults
        config = {**self.get_default_config(), **self.config}
        
        print(f"🎯 Starting simple centerline tracing on {image.shape} image...")
        
        # Optimization: Downsample very large images for faster processing
        original_image = image.copy()
        downsample_factor = 1
        max_dimension = config.get("max_dimension", 2048)
        
        if max(image.shape) > max_dimension:
            downsample_factor = max(image.shape) / max_dimension
            new_height = int(image.shape[0] / downsample_factor)
            new_width = int(image.shape[1] / downsample_factor)
            
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            print(f"🔽 Downsampled image from {original_image.shape} to {image.shape} (factor: {downsample_factor:.1f}x)")
        
        # Simple preprocessing
        print("📋 Simple preprocessing...")
        processed_image = self._simple_preprocess(image, config)
        
        # Apply skeletonization
        print("🦴 Applying skeletonization...")
        skeleton = self._skeletonize(processed_image)
        
        # Extract paths from skeleton
        print("🔍 Extracting paths from skeleton...")
        paths = self._extract_paths_simple(skeleton, config)
        
        if not paths:
            print("❌ No paths extracted from skeleton")
            return []
        
        # Basic filtering
        print(f"🔍 Filtering {len(paths)} paths...")
        paths = self._filter_paths_simple(paths, config)
        print(f"   Kept {len(paths)} paths after filtering")
        
        # Minimal simplification
        if config["douglas_peucker_epsilon"] > 0 and paths:
            print(f"📐 Minimal path simplification...")
            original_points = sum(len(path) for path in paths)
            paths = [self._simplify_path(path, config["douglas_peucker_epsilon"]) 
                    for path in paths]
            simplified_points = sum(len(path) for path in paths)
            print(f"   Simplified from {original_points:,} to {simplified_points:,} points")
        
        # Scale paths back up if image was downsampled
        if downsample_factor > 1:
            print(f"🔼 Scaling paths back up by factor {downsample_factor:.1f}x...")
            scaled_paths = []
            for path in paths:
                scaled_path = [(x * downsample_factor, y * downsample_factor) for x, y in path]
                scaled_paths.append(scaled_path)
            paths = scaled_paths
        
        total_time = time.time() - start_time
        print(f"🎉 Simple centerline tracing complete: {len(paths)} paths in {total_time:.1f}s")
        
        return paths
    
    def _simple_preprocess(self, image: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Simple preprocessing - just grayscale conversion and thresholding."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            gray = image.astype(np.uint8)
        
        print(f"   Grayscale: range {gray.min()}-{gray.max()}, mean {gray.mean():.1f}")
        
        # Simple thresholding
        if config.get("auto_threshold", True):
            # Use Otsu's method for automatic threshold selection
            threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            print(f"   Auto threshold: {threshold}")
        else:
            threshold = config.get("threshold", 127)
            binary = (gray > threshold).astype(np.uint8) * 255
            print(f"   Fixed threshold: {threshold}")
        
        fg_pixels = np.sum(binary > 0)
        fg_percent = fg_pixels / binary.size * 100
        print(f"   Foreground: {fg_pixels:,} pixels ({fg_percent:.1f}%)")
        
        return binary
    
    def _skeletonize(self, binary_image: np.ndarray) -> np.ndarray:
        """Apply skeletonization with minimal preprocessing."""
        # Convert to boolean for skeletonization
        binary_bool = binary_image > 127
        
        # Apply skeletonization
        skeleton = skeletonize(binary_bool)
        
        # Convert back to uint8
        skeleton_image = (skeleton * 255).astype(np.uint8)
        skeleton_pixels = np.sum(skeleton)
        print(f"   Skeleton: {skeleton_pixels:,} pixels")
        
        return skeleton_image
    
    def _extract_paths_simple(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract paths using the most efficient method available."""
        # Use graph-based approach if sknw is available (much faster)
        if SKNW_AVAILABLE:
            try:
                return self._extract_paths_with_sknw(skeleton, config)
            except Exception as e:
                print(f"⚠️ Graph-based extraction failed: {str(e)}")
                print("   Falling back to component tracing...")
        
        # Fallback to simple component tracing
        return self._extract_paths_components(skeleton, config)
    
    def _extract_paths_with_sknw(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract paths using sknw graph-based skeleton network analysis."""
        # Use sknw to build the skeleton network graph
        graph = sknw.build_sknw(skeleton, ring=False, full=False)
        
        print(f"   Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        
        # Extract path coordinates from graph edges
        paths = []
        min_path_length = config.get("min_path_length", 5)
        
        for (start_node, end_node) in graph.edges():
            edge_data = graph[start_node][end_node]
            if 'pts' not in edge_data:
                continue
                
            path_coords = edge_data['pts']
            
            # Skip very short paths
            if len(path_coords) < min_path_length:
                continue
            
            # Convert from (row, col) to (x, y) format
            path = [(float(col), float(row)) for row, col in path_coords]
            paths.append(path)
        
        return paths
    
    def _extract_paths_components(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Simple component-based path extraction with minimal processing."""
        import time
        
        # Find connected components
        num_labels, labels = cv2.connectedComponents(skeleton)
        print(f"   Found {num_labels-1} connected components")
        
        paths = []
        processed = 0
        
        # Process components (with reasonable limits)
        max_components = min(num_labels - 1, 1000)  # Limit to prevent hanging
        
        for label in range(1, min(num_labels, max_components + 1)):
            component_mask = (labels == label)
            component_size = np.sum(component_mask)
            
            # Skip tiny components
            min_size = config.get("min_component_size", 3)
            if component_size < min_size:
                continue
            
            # Skip huge components that would take too long
            if component_size > skeleton.size * 0.05:  # > 5% of image
                continue
            
            # Extract simple path from component
            try:
                component_path = self._trace_component_simple(component_mask)
                if component_path and len(component_path) >= 2:
                    paths.append(component_path)
                    processed += 1
            except Exception:
                continue
        
        print(f"   Processed {processed} components into {len(paths)} paths")
        return paths
    
    def _trace_component_simple(self, component_mask: np.ndarray) -> List[Tuple[float, float]]:
        """Simple component tracing - just follow pixels in order."""
        # Get all skeleton pixels
        skeleton_pixels = np.where(component_mask)
        if len(skeleton_pixels[0]) == 0:
            return []
        
        # Convert to list of (y, x) coordinates
        pixels = list(zip(skeleton_pixels[0], skeleton_pixels[1]))
        
        if len(pixels) == 1:
            y, x = pixels[0]
            return [(float(x), float(y))]
        
        # Simple approach: start from first pixel and find nearest unvisited neighbor
        path = [pixels[0]]
        visited = {pixels[0]}
        current = pixels[0]
        
        while len(visited) < len(pixels):
            # Find nearest unvisited pixel
            min_dist = float('inf')
            next_pixel = None
            
            cy, cx = current
            for py, px in pixels:
                if (py, px) in visited:
                    continue
                
                # Check if it's a neighbor (8-connected)
                if abs(py - cy) <= 1 and abs(px - cx) <= 1:
                    dist = abs(py - cy) + abs(px - cx)  # Manhattan distance
                    if dist < min_dist:
                        min_dist = dist
                        next_pixel = (py, px)
            
            if next_pixel is None:
                # No adjacent neighbors, find closest remaining pixel
                for py, px in pixels:
                    if (py, px) in visited:
                        continue
                    
                    dist = abs(py - cy) + abs(px - cx)
                    if dist < min_dist:
                        min_dist = dist
                        next_pixel = (py, px)
            
            if next_pixel is None:
                break
            
            path.append(next_pixel)
            visited.add(next_pixel)
            current = next_pixel
        
        # Convert to (x, y) coordinates
        return [(float(x), float(y)) for y, x in path]
    
    def _filter_paths_simple(self, paths: List[List[Tuple[float, float]]], config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Simple path filtering."""
        min_length = config.get("min_path_length", 5)
        
        filtered = []
        for path in paths:
            if len(path) >= min_length:
                filtered.append(path)
        
        return filtered
    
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
            return path
        
        if len(simplified.shape) == 3:
            return [(float(point[0][0]), float(point[0][1])) for point in simplified]
        else:
            return [(float(point[0]), float(point[1])) for point in simplified]
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine."""
        return {
            "name": self.__class__.__name__,
            "description": "Simple centerline tracing with minimal processing to avoid spurious connections",
            "version": "1.0.0"
        }