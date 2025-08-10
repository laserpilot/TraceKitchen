"""Junction analysis utilities for skeleton-based path tracing."""

from typing import List, Tuple, Dict, Set, Optional
import numpy as np
from collections import defaultdict
import cv2


class JunctionAnalyzer:
    """Analyzes skeleton junctions and provides junction-aware path extraction."""
    
    def __init__(self):
        """Initialize junction analyzer."""
        pass
    
    def analyze_skeleton_junctions(self, skeleton: np.ndarray) -> Dict[str, any]:
        """Analyze skeleton structure to identify junctions and endpoints.
        
        Args:
            skeleton: Binary skeleton image
            
        Returns:
            Dictionary containing junction analysis results
        """
        # Find all skeleton pixels
        skeleton_coords = np.where(skeleton > 0)
        if len(skeleton_coords[0]) == 0:
            return {
                "junctions": [],
                "endpoints": [],
                "regular_points": [],
                "connectivity_map": {}
            }
        
        skeleton_pixels = set(zip(skeleton_coords[0], skeleton_coords[1]))
        
        # Classify each skeleton pixel
        junctions = []
        endpoints = []
        regular_points = []
        connectivity_map = {}
        
        for y, x in skeleton_pixels:
            neighbors = self._get_skeleton_neighbors(x, y, skeleton_pixels)
            num_neighbors = len(neighbors)
            
            connectivity_map[(x, y)] = neighbors
            
            if num_neighbors == 1:
                endpoints.append((x, y))
            elif num_neighbors >= 3:
                junctions.append((x, y))
            else:
                regular_points.append((x, y))
        
        return {
            "junctions": junctions,
            "endpoints": endpoints, 
            "regular_points": regular_points,
            "connectivity_map": connectivity_map
        }
    
    def extract_junction_aware_paths(self, skeleton: np.ndarray, 
                                   min_path_length: int = 5) -> List[List[Tuple[float, float]]]:
        """Extract paths from skeleton with proper junction handling.
        
        Args:
            skeleton: Binary skeleton image
            min_path_length: Minimum path length to keep
            
        Returns:
            List of paths that properly handle junctions
        """
        # Analyze skeleton structure
        analysis = self.analyze_skeleton_junctions(skeleton)
        
        if not analysis["connectivity_map"]:
            return []
        
        # Extract paths between junctions and endpoints
        paths = self._trace_junction_aware_paths(analysis)
        
        # Filter by minimum length
        filtered_paths = [path for path in paths if len(path) >= min_path_length]
        
        return filtered_paths
    
    def _get_skeleton_neighbors(self, x: int, y: int, skeleton_pixels: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Get 8-connected neighbors of a skeleton pixel.
        
        Args:
            x, y: Pixel coordinates
            skeleton_pixels: Set of all skeleton pixel coordinates
            
        Returns:
            List of neighboring skeleton pixels
        """
        neighbors = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = (x + dx, y + dy)
                if neighbor in skeleton_pixels:
                    neighbors.append(neighbor)
        
        return neighbors
    
    def _trace_junction_aware_paths(self, analysis: Dict[str, any]) -> List[List[Tuple[float, float]]]:
        """Trace paths between junctions and endpoints.
        
        Args:
            analysis: Junction analysis results
            
        Returns:
            List of traced paths
        """
        connectivity_map = analysis["connectivity_map"]
        junctions = set(analysis["junctions"])
        endpoints = set(analysis["endpoints"])
        
        # Find all path segments (between junctions/endpoints)
        visited_edges = set()
        paths = []
        
        # Start from all junctions and endpoints
        start_points = list(junctions) + list(endpoints)
        
        for start_point in start_points:
            neighbors = connectivity_map.get(start_point, [])
            
            for neighbor in neighbors:
                # Check if this edge has already been traced
                edge = tuple(sorted([start_point, neighbor]))
                if edge in visited_edges:
                    continue
                
                # Trace path from start_point through neighbor
                path = self._trace_path_segment(start_point, neighbor, connectivity_map, 
                                              junctions, endpoints, visited_edges)
                
                if len(path) >= 2:
                    # Convert to (x, y) format for consistency
                    converted_path = [(float(x), float(y)) for x, y in path]
                    paths.append(converted_path)
        
        return paths
    
    def _trace_path_segment(self, start: Tuple[int, int], next_point: Tuple[int, int],
                          connectivity_map: Dict[Tuple[int, int], List[Tuple[int, int]]],
                          junctions: Set[Tuple[int, int]], endpoints: Set[Tuple[int, int]],
                          visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]]) -> List[Tuple[int, int]]:
        """Trace a single path segment between junctions/endpoints.
        
        Args:
            start: Starting point (junction or endpoint)
            next_point: Next point to trace through
            connectivity_map: Map of pixel connectivity
            junctions: Set of junction points
            endpoints: Set of endpoint points
            visited_edges: Set of already traced edges
            
        Returns:
            Traced path segment
        """
        path = [start, next_point]
        current = next_point
        previous = start
        
        # Mark the first edge as visited
        visited_edges.add(tuple(sorted([start, next_point])))
        
        while True:
            # If we've reached a junction or endpoint, stop
            if current in junctions or current in endpoints:
                break
            
            neighbors = connectivity_map.get(current, [])
            
            # Find the next unvisited neighbor (excluding where we came from)
            next_candidates = [n for n in neighbors if n != previous]
            
            if not next_candidates:
                break  # Dead end
            
            if len(next_candidates) > 1:
                # Multiple choices - this shouldn't happen with proper junction detection
                # Choose the one that continues the path direction best
                next_point = self._choose_best_continuation(path, next_candidates)
            else:
                next_point = next_candidates[0]
            
            # Mark edge as visited
            edge = tuple(sorted([current, next_point]))
            if edge in visited_edges:
                break  # Would create a loop
            visited_edges.add(edge)
            
            path.append(next_point)
            previous = current
            current = next_point
        
        return path
    
    def _choose_best_continuation(self, path: List[Tuple[int, int]], 
                                candidates: List[Tuple[int, int]]) -> Tuple[int, int]:
        """Choose the best continuation point based on path direction.
        
        Args:
            path: Current path
            candidates: Possible next points
            
        Returns:
            Best next point
        """
        if len(path) < 2:
            return candidates[0]
        
        # Calculate current direction
        current_dir = np.array(path[-1]) - np.array(path[-2])
        current_dir = current_dir / (np.linalg.norm(current_dir) + 1e-10)
        
        best_candidate = candidates[0]
        best_score = -2  # Worst possible dot product
        
        for candidate in candidates:
            # Calculate direction to candidate
            candidate_dir = np.array(candidate) - np.array(path[-1])
            candidate_dir = candidate_dir / (np.linalg.norm(candidate_dir) + 1e-10)
            
            # Score based on direction similarity (dot product)
            score = np.dot(current_dir, candidate_dir)
            
            if score > best_score:
                best_score = score
                best_candidate = candidate
        
        return best_candidate
    
    def visualize_junction_analysis(self, skeleton: np.ndarray, 
                                  analysis: Dict[str, any]) -> np.ndarray:
        """Create a visualization of junction analysis results.
        
        Args:
            skeleton: Original skeleton
            analysis: Junction analysis results
            
        Returns:
            Color-coded visualization image
        """
        height, width = skeleton.shape
        viz = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw skeleton in gray
        skeleton_mask = skeleton > 0
        viz[skeleton_mask] = [128, 128, 128]
        
        # Draw regular points in white
        for x, y in analysis["regular_points"]:
            if 0 <= y < height and 0 <= x < width:
                viz[y, x] = [255, 255, 255]
        
        # Draw endpoints in green
        for x, y in analysis["endpoints"]:
            if 0 <= y < height and 0 <= x < width:
                viz[y, x] = [0, 255, 0]
        
        # Draw junctions in red
        for x, y in analysis["junctions"]:
            if 0 <= y < height and 0 <= x < width:
                viz[y, x] = [255, 0, 0]
                # Mark junction area for visibility
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < height and 0 <= nx < width and (dx != 0 or dy != 0):
                            if viz[ny, nx, 0] < 200:  # Don't overwrite other junctions
                                viz[ny, nx] = [200, 0, 0]
        
        return viz
    
    def get_junction_statistics(self, analysis: Dict[str, any]) -> Dict[str, int]:
        """Get statistics about the junction analysis.
        
        Args:
            analysis: Junction analysis results
            
        Returns:
            Dictionary with statistics
        """
        return {
            "num_junctions": len(analysis["junctions"]),
            "num_endpoints": len(analysis["endpoints"]),
            "num_regular_points": len(analysis["regular_points"]),
            "total_skeleton_pixels": (len(analysis["junctions"]) + 
                                    len(analysis["endpoints"]) + 
                                    len(analysis["regular_points"])),
            "connectivity_complexity": np.mean([len(neighbors) for neighbors in 
                                              analysis["connectivity_map"].values()]) if analysis["connectivity_map"] else 0
        }