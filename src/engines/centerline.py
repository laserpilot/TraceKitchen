"""Centerline tracing engine using skeletonization and contour detection."""

from typing import List, Dict, Any, Tuple
import numpy as np
from skimage.morphology import skeletonize, thin
from skimage.filters import gaussian
import cv2

# Graph-based skeleton analysis for efficient path extraction
try:
    import sknw
    SKNW_AVAILABLE = True
except ImportError:
    SKNW_AVAILABLE = False
    print("⚠️ sknw library not available - falling back to legacy path extraction")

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
            "connect_endpoints": False,     # Attempt to connect nearby endpoints (disabled by default for complex drawings)
            "endpoint_distance": 2.0,      # Maximum distance to connect endpoints (reduced for precision)
            "max_dimension": 2048          # Downsample images larger than this
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using centerline extraction with progress tracking.
        
        Args:
            image: Binary image (0=background, 255=foreground)
            
        Returns:
            List of paths as coordinate sequences
        """
        import time
        start_time = time.time()
        
        # Get configuration with defaults
        config = {**self.get_default_config(), **self.config}
        config["min_component_size"] = 5  # Add minimum component size to reduce noise
        
        print(f"🎯 Starting centerline tracing on {image.shape} image...")
        
        # Optimization: Downsample very large images for faster processing
        original_image = image.copy()
        downsample_factor = 1
        max_dimension = config.get("max_dimension", 2048)  # Default max dimension
        
        if max(image.shape) > max_dimension:
            downsample_factor = max(image.shape) / max_dimension
            new_height = int(image.shape[0] / downsample_factor)
            new_width = int(image.shape[1] / downsample_factor)
            
            import cv2
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            print(f"🔽 Downsampled image from {original_image.shape} to {image.shape} (factor: {downsample_factor:.1f}x)")
            print(f"   This will speed up processing significantly")
        
        # Preprocess image
        print("📋 Preprocessing image...")
        binary_image = self.preprocess_image(image)
        fg_pixels = np.sum(binary_image > 127)
        print(f"   Foreground pixels: {fg_pixels:,} ({fg_pixels/image.size*100:.1f}%)")
        
        # Apply smoothing if requested
        if config["smoothing_sigma"] > 0:
            print(f"🌊 Applying Gaussian smoothing (sigma={config['smoothing_sigma']})...")
            smoothed = gaussian(binary_image.astype(float), sigma=config["smoothing_sigma"])
            # Use a lower threshold for smoothed binary images
            binary_image = (smoothed > 0.5 * np.max(smoothed)).astype(np.uint8) * 255
        
        # Convert to binary for skeletonization (True/False)
        binary_bool = binary_image > 127
        
        # Apply skeletonization with timing
        print(f"🦴 Applying {config['skeleton_method']} skeletonization...")
        skel_start = time.time()
        if config["skeleton_method"] == "thin":
            skeleton = thin(binary_bool)
        else:
            skeleton = skeletonize(binary_bool)
        skel_time = time.time() - skel_start
        
        # Convert back to uint8
        skeleton_image = (skeleton * 255).astype(np.uint8)
        skeleton_pixels = np.sum(skeleton)
        print(f"✅ Skeletonization complete in {skel_time:.1f}s - {skeleton_pixels:,} skeleton pixels")
        
        if skeleton_pixels == 0:
            print("❌ No skeleton pixels found - check preprocessing")
            return []
        
        if skeleton_pixels > 500000:  # > 500K skeleton pixels
            print("⚠️ Very complex skeleton - this may take several minutes")
        
        # Extract paths from skeleton
        paths = self._extract_paths_from_skeleton(skeleton_image, config)
        
        if not paths:
            print("❌ No paths extracted from skeleton")
            return []
        
        # Filter by minimum length
        print(f"🔍 Filtering paths by minimum length ({config['min_path_length']} pixels)...")
        original_count = len(paths)
        paths = [path for path in paths if len(path) >= config["min_path_length"]]
        filtered_count = len(paths)
        print(f"   Kept {filtered_count}/{original_count} paths after length filtering")
        
        # Simplify paths using Douglas-Peucker algorithm
        if config["douglas_peucker_epsilon"] > 0 and paths:
            print(f"📐 Simplifying paths (epsilon={config['douglas_peucker_epsilon']})...")
            original_points = sum(len(path) for path in paths)
            paths = [self._simplify_path(path, config["douglas_peucker_epsilon"]) 
                    for path in paths]
            simplified_points = sum(len(path) for path in paths)
            print(f"   Simplified from {original_points:,} to {simplified_points:,} points")
        
        # Connect nearby endpoints if requested (disabled by default to prevent spurious connections)
        if config["connect_endpoints"] and len(paths) > 1:
            print(f"🔗 Connecting nearby endpoints (distance={config['endpoint_distance']})...")
            original_path_count = len(paths)
            paths = self._connect_endpoints_conservative(paths, config["endpoint_distance"])
            connected_path_count = len(paths)
            print(f"   Connected paths: {original_path_count} -> {connected_path_count}")
        
        # Scale paths back up if image was downsampled
        if downsample_factor > 1:
            print(f"🔼 Scaling paths back up by factor {downsample_factor:.1f}x...")
            scaled_paths = []
            for path in paths:
                scaled_path = [(x * downsample_factor, y * downsample_factor) for x, y in path]
                scaled_paths.append(scaled_path)
            paths = scaled_paths
            print(f"   Scaled {len(paths)} paths to original image dimensions")
        
        total_time = time.time() - start_time
        print(f"🎉 Centerline tracing complete: {len(paths)} paths in {total_time:.1f}s")
        
        return paths
    
    def _extract_paths_from_skeleton(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract continuous paths from skeletonized image using graph-based approach.
        
        Uses sknw library for efficient skeleton network analysis when available,
        with fallback to legacy component tracing for compatibility.
        """
        import time
        start_time = time.time()
        
        print("🔍 Extracting paths from skeleton...")
        
        # Use graph-based approach if sknw is available
        if SKNW_AVAILABLE:
            try:
                paths = self._extract_paths_with_sknw(skeleton, config)
                total_time = time.time() - start_time
                print(f"✅ Graph-based path extraction complete: {len(paths)} paths in {total_time:.3f}s")
                return paths
            except Exception as e:
                print(f"⚠️ Graph-based extraction failed: {str(e)}")
                print("   Falling back to legacy component tracing...")
        
        # Fallback to legacy approach
        return self._extract_paths_legacy(skeleton, config)
    
    def _extract_paths_with_sknw(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract paths using sknw graph-based skeleton network analysis.
        
        This is significantly faster and more robust than component tracing,
        especially for complex interconnected skeletons.
        """
        import time
        
        # Build graph representation of skeleton
        # Nodes represent junctions and endpoints, edges represent path segments
        print("   Building skeleton graph with sknw...")
        graph_start = time.time()
        
        # Use sknw to build the skeleton network graph
        # ring=False: Don't force closed loops
        # full=False: Use simplified graph structure for path extraction
        graph = sknw.build_sknw(skeleton, ring=False, full=False)
        
        graph_time = time.time() - graph_start
        print(f"   Graph built in {graph_time:.3f}s: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        
        # Extract path coordinates from graph edges
        paths = []
        min_path_length = config.get("min_path_length", 10)
        
        for (start_node, end_node) in graph.edges():
            # Each edge contains 'pts' attribute with the pixel coordinates of the path
            edge_data = graph[start_node][end_node]
            if 'pts' not in edge_data:
                continue
                
            # Get path coordinates (in row, col format)
            path_coords = edge_data['pts']
            
            # Skip very short paths
            if len(path_coords) < min_path_length:
                continue
            
            # Convert from (row, col) to (x, y) format
            path = [(float(col), float(row)) for row, col in path_coords]
            paths.append(path)
        
        print(f"   Extracted {len(paths)} paths from graph (min length: {min_path_length} pixels)")
        return paths
    
    def _extract_paths_legacy(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Legacy path extraction using connected component tracing.
        
        This is the original implementation kept for compatibility.
        Performance may be poor on complex skeletons.
        """
        import time
        
        paths = []
        start_time = time.time()
        
        print("   Using legacy connected component approach...")
        
        # Find connected components in skeleton
        print("   Finding connected components in skeleton...")
        num_labels, labels = cv2.connectedComponents(skeleton)
        print(f"   Found {num_labels-1} connected components")
        
        if num_labels > 1000:
            print(f"⚠️ Many components ({num_labels-1}) - this may take a while")
        
        # Process components with progress tracking and optimization
        processed = 0
        skipped = 0
        timeout_seconds = 600  # 10 minute timeout
        
        # Optimization: Sort components by size (process largest first for better results)
        component_sizes = []
        for label in range(1, num_labels):
            component_mask = (labels == label)
            component_size = np.sum(component_mask)
            component_sizes.append((label, component_size))
        
        # Sort by size (largest first) but limit to prevent too much overhead
        if len(component_sizes) < 1000:  # Only sort if reasonable number
            component_sizes.sort(key=lambda x: x[1], reverse=True)
            print(f"   Sorted components by size (largest first)")
        
        for i, (label, component_size) in enumerate(component_sizes):
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                print(f"⏰ Timeout after {elapsed:.1f}s - processed {processed}/{len(component_sizes)} components")
                break
            
            # Progress update for large numbers of components
            if len(component_sizes) > 100 and i % max(1, len(component_sizes)//20) == 0:
                progress_pct = (i / len(component_sizes)) * 100
                print(f"   Processing component {i+1}/{len(component_sizes)} ({progress_pct:.0f}%) - {len(paths)} paths so far")
            
            # Skip very small components early (adaptive threshold based on image size)
            min_component_size = max(config.get("min_component_size", 5), 
                                   int(skeleton.size / 100000))  # Larger images = higher threshold
            if component_size < min_component_size:
                skipped += 1
                continue
            
            # Skip extremely large components that would take too long (>10% of image)
            if component_size > skeleton.size * 0.1:
                print(f"   ⚠️ Skipping very large component {label} ({component_size:,} pixels, {component_size/skeleton.size*100:.1f}% of image)")
                skipped += 1
                continue
            
            # Get component mask
            component_mask = (labels == label)
            
            # Extract ordered path from skeleton pixels with timeout
            component_start = time.time()
            try:
                component_path = self._trace_skeleton_component(component_mask)
                component_time = time.time() - component_start
                
                # Warn about slow components
                if component_time > 1.0:
                    print(f"   ⚠️ Component {label} took {component_time:.1f}s (size: {component_size} pixels)")
                
                if component_path and len(component_path) >= 2:
                    paths.append(component_path)
                    processed += 1
                
            except Exception as e:
                print(f"   ❌ Component {label} failed: {str(e)}")
                continue
        
        total_time = time.time() - start_time
        print(f"✅ Legacy path extraction complete: {len(paths)} paths from {processed} components in {total_time:.1f}s")
        if skipped > 0:
            print(f"   Skipped {skipped} small components")
        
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
    
    def _connect_endpoints_conservative(self, paths: List[List[Tuple[float, float]]], max_distance: float) -> List[List[Tuple[float, float]]]:
        """Connect nearby endpoints with conservative validation to prevent spurious connections."""
        if len(paths) < 2:
            return paths
        
        # Find all endpoints with their path directions
        endpoints = []
        for i, path in enumerate(paths):
            if len(path) >= 2:
                # Calculate direction vectors for start and end of path
                start_dir = self._get_path_direction(path, from_start=True)
                end_dir = self._get_path_direction(path, from_start=False)
                
                endpoints.append((i, 0, path[0], start_dir))   # Start of path with direction
                endpoints.append((i, -1, path[-1], end_dir))   # End of path with direction
        
        # Find valid connections with angle validation
        connections = []
        used_endpoints = set()
        
        for i, (path_i, pos_i, point_i, dir_i) in enumerate(endpoints):
            if i in used_endpoints:
                continue
                
            for j, (path_j, pos_j, point_j, dir_j) in enumerate(endpoints[i+1:], i+1):
                if j in used_endpoints or path_i == path_j:
                    continue
                
                # Calculate distance
                distance = np.sqrt((point_i[0] - point_j[0])**2 + (point_i[1] - point_j[1])**2)
                
                if distance <= max_distance:
                    # Validate connection angle - directions should be roughly aligned or opposite
                    angle_valid = self._validate_connection_angle(dir_i, dir_j, pos_i, pos_j)
                    
                    if angle_valid:
                        connections.append((i, j, path_i, pos_i, path_j, pos_j))
                        used_endpoints.add(i)
                        used_endpoints.add(j)
                        break
        
        # Apply connections by merging paths (same logic as original)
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
    
    def _get_path_direction(self, path: List[Tuple[float, float]], from_start: bool = True) -> Tuple[float, float]:
        """Get normalized direction vector from start or end of path."""
        if len(path) < 2:
            return (0.0, 0.0)
        
        if from_start:
            # Direction from first to second point
            p1, p2 = path[0], path[1] if len(path) > 1 else path[0]
        else:
            # Direction from second-to-last to last point
            p1, p2 = path[-2] if len(path) > 1 else path[-1], path[-1]
        
        # Calculate direction vector
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        
        # Normalize
        length = np.sqrt(dx*dx + dy*dy)
        if length > 0:
            return (dx/length, dy/length)
        else:
            return (0.0, 0.0)
    
    def _validate_connection_angle(self, dir1: Tuple[float, float], dir2: Tuple[float, float], 
                                 pos1: int, pos2: int) -> bool:
        """Validate that two endpoints can be connected based on their directions."""
        # For connecting endpoints, the directions should be roughly aligned
        # pos1/pos2: 0 = start of path, -1 = end of path
        
        # Calculate dot product to measure alignment
        dot_product = dir1[0] * dir2[0] + dir1[1] * dir2[1]
        
        # Connection rules based on endpoint positions:
        if pos1 == 0 and pos2 == 0:
            # Start to start - directions should be opposite (dot product < 0)
            return dot_product < -0.5  # cos(120°) ≈ -0.5, allows some angle variation
        elif pos1 == -1 and pos2 == -1:
            # End to end - directions should be opposite
            return dot_product < -0.5
        else:
            # Start to end or end to start - directions should be aligned (dot product > 0)
            return dot_product > 0.5  # cos(60°) ≈ 0.5, allows some angle variation