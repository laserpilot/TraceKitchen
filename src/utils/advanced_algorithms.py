"""Advanced algorithms integration: Skan, RDP, multiple skeletonization methods."""

from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import cv2
from skimage import morphology
from skimage.morphology import medial_axis, skeletonize, thin
import warnings

# Optional library imports with fallbacks
try:
    import skan
    SKAN_AVAILABLE = True
except ImportError:
    SKAN_AVAILABLE = False
    warnings.warn("skan library not available - advanced skeleton analysis disabled")

try:
    from rdp import rdp
    RDP_AVAILABLE = True
except ImportError:
    RDP_AVAILABLE = False
    warnings.warn("rdp library not available - falling back to OpenCV simplification")

try:
    import bezier
    BEZIER_LIB_AVAILABLE = True
except ImportError:
    BEZIER_LIB_AVAILABLE = False
    warnings.warn("bezier library not available - using basic curve fitting")


class SkeletonizationMethod:
    """Available skeletonization methods."""
    
    @staticmethod
    def zhang_suen(binary_image: np.ndarray) -> np.ndarray:
        """Zhang-Suen skeletonization (standard scikit-image method)."""
        return skeletonize(binary_image > 127)
    
    @staticmethod  
    def medial_axis_transform(binary_image: np.ndarray) -> np.ndarray:
        """Medial axis transform based on distance transform."""
        return medial_axis(binary_image > 127)
    
    @staticmethod
    def morphological_thin(binary_image: np.ndarray) -> np.ndarray:
        """Morphological thinning."""
        return thin(binary_image > 127)
    
    @staticmethod
    def distance_based_skeleton(binary_image: np.ndarray, threshold_ratio: float = 0.7) -> np.ndarray:
        """Distance transform based skeletonization."""
        # Convert to binary
        binary = binary_image > 127
        
        # Calculate distance transform
        dist = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
        
        # Normalize and threshold
        normalized_dist = dist / np.max(dist) if np.max(dist) > 0 else dist
        skeleton = normalized_dist > threshold_ratio
        
        return skeleton
    
    @staticmethod
    def get_available_methods() -> Dict[str, Dict[str, Any]]:
        """Get information about available skeletonization methods."""
        return {
            "zhang_suen": {
                "name": "Zhang-Suen",
                "description": "Standard morphological skeletonization",
                "parameters": {},
                "good_for": "General line art, technical drawings"
            },
            "medial_axis": {
                "name": "Medial Axis Transform",
                "description": "Distance-based medial axis extraction",
                "parameters": {},
                "good_for": "Thick lines, filled shapes"
            },
            "morphological_thin": {
                "name": "Morphological Thinning", 
                "description": "Alternative thinning algorithm",
                "parameters": {},
                "good_for": "Complex branching structures"
            },
            "distance_based": {
                "name": "Distance-Based Skeleton",
                "description": "Threshold-based distance transform skeleton",
                "parameters": {
                    "threshold_ratio": {
                        "min": 0.1, "max": 1.0, "step": 0.1, "default": 0.7,
                        "description": "Distance threshold ratio"
                    }
                },
                "good_for": "Variable thickness lines"
            }
        }


class AdvancedSkeletonAnalyzer:
    """Advanced skeleton analysis using Skan library when available."""
    
    @staticmethod
    def analyze_skeleton_skan(skeleton: np.ndarray, pixel_size: float = 1.0) -> Optional[Dict[str, Any]]:
        """Analyze skeleton using Skan library for detailed network analysis."""
        if not SKAN_AVAILABLE:
            return None
            
        try:
            # Build skeleton network
            branch_data = skan.summarize(skeleton, pixel_size=pixel_size)
            
            # Extract network statistics
            stats = {
                "total_length": float(branch_data['branch-distance'].sum()),
                "num_branches": len(branch_data),
                "num_endpoints": len(branch_data[branch_data['branch-type'] == 1]),
                "num_junctions": len(branch_data[branch_data['branch-type'] == 2]),  
                "avg_branch_length": float(branch_data['branch-distance'].mean()),
                "max_branch_length": float(branch_data['branch-distance'].max()),
                "min_branch_length": float(branch_data['branch-distance'].min()),
            }
            
            # Additional network metrics
            if len(branch_data) > 0:
                stats["complexity"] = stats["num_junctions"] / (stats["num_endpoints"] + 1e-6)
                stats["density"] = stats["total_length"] / skeleton.size
            
            return {
                "statistics": stats,
                "branch_data": branch_data,
                "skeleton_network": True
            }
            
        except Exception as e:
            warnings.warn(f"Skan analysis failed: {e}")
            return None
    
    @staticmethod
    def extract_paths_skan(skeleton: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Extract paths using Skan's network analysis."""
        if not SKAN_AVAILABLE:
            return []
            
        try:
            # Analyze skeleton
            branch_data = skan.summarize(skeleton)
            
            paths = []
            for idx, branch in branch_data.iterrows():
                # Get path coordinates
                path_coords = skan.path.branch_to_coords(skeleton, branch)
                
                if len(path_coords) >= 2:
                    # Convert from (row, col) to (x, y) format
                    path = [(float(col), float(row)) for row, col in path_coords]
                    paths.append(path)
            
            return paths
            
        except Exception as e:
            warnings.warn(f"Skan path extraction failed: {e}")
            return []


class AdvancedCurveFitting:
    """Advanced curve fitting with RDP and Bezier curves."""
    
    @staticmethod
    def simplify_rdp(path: List[Tuple[float, float]], epsilon: float = 1.0) -> List[Tuple[float, float]]:
        """Simplify path using Ramer-Douglas-Peucker algorithm."""
        if not RDP_AVAILABLE or len(path) < 3:
            # Fallback to OpenCV approximation
            return AdvancedCurveFitting._opencv_simplify(path, epsilon)
        
        try:
            # Convert to numpy array
            path_array = np.array(path)
            
            # Apply RDP algorithm
            simplified = rdp(path_array, epsilon=epsilon)
            
            # Convert back to list of tuples
            return [(float(point[0]), float(point[1])) for point in simplified]
            
        except Exception as e:
            warnings.warn(f"RDP simplification failed: {e}")
            return AdvancedCurveFitting._opencv_simplify(path, epsilon)
    
    @staticmethod
    def _opencv_simplify(path: List[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
        """Fallback simplification using OpenCV."""
        if len(path) < 3:
            return path
        
        points = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
        simplified = cv2.approxPolyDP(points, epsilon, closed=False)
        
        if simplified.shape[0] == 0:
            return path
        
        if len(simplified.shape) == 3:
            return [(float(point[0][0]), float(point[0][1])) for point in simplified]
        else:
            return [(float(point[0]), float(point[1])) for point in simplified]
    
    @staticmethod
    def fit_bezier_curves_advanced(path: List[Tuple[float, float]], 
                                 max_error: float = 2.0) -> List[Dict[str, Any]]:
        """Fit Bezier curves using advanced library when available."""
        if not BEZIER_LIB_AVAILABLE or len(path) < 4:
            return AdvancedCurveFitting._basic_bezier_fit(path, max_error)
        
        try:
            # Convert to numpy array
            path_array = np.array(path).T  # Transpose for bezier library format
            
            # Fit Bezier curve
            curve = bezier.Curve.from_nodes(path_array)
            
            # Evaluate curve at multiple points for smooth output
            s_vals = np.linspace(0.0, 1.0, max(len(path) // 2, 10))
            evaluated_points = curve.evaluate_multi(s_vals)
            
            # Convert back to path format
            smooth_path = [(float(x), float(y)) for x, y in evaluated_points.T]
            
            return [{
                "type": "bezier",
                "control_points": path_array.T.tolist(),
                "path": smooth_path,
                "error": 0.0  # Placeholder - would need error calculation
            }]
            
        except Exception as e:
            warnings.warn(f"Advanced Bezier fitting failed: {e}")
            return AdvancedCurveFitting._basic_bezier_fit(path, max_error)
    
    @staticmethod
    def _basic_bezier_fit(path: List[Tuple[float, float]], 
                         max_error: float) -> List[Dict[str, Any]]:
        """Basic Bezier curve fitting fallback."""
        if len(path) < 4:
            return [{"type": "polyline", "path": path, "error": 0.0}]
        
        # Simple cubic Bezier fit
        start = path[0]
        end = path[-1]
        
        # Estimate control points
        path_length = len(path)
        cp1_idx = max(1, path_length // 3)
        cp2_idx = min(path_length - 2, 2 * path_length // 3)
        
        cp1 = path[cp1_idx]
        cp2 = path[cp2_idx]
        
        return [{
            "type": "cubic_bezier",
            "control_points": [start, cp1, cp2, end],
            "path": path,  # Could generate smooth curve here
            "error": max_error  # Approximate
        }]
    
    @staticmethod
    def get_curve_fitting_options() -> Dict[str, Dict[str, Any]]:
        """Get available curve fitting options."""
        options = {
            "rdp_simplification": {
                "name": "Ramer-Douglas-Peucker",
                "description": "Polyline simplification",
                "available": RDP_AVAILABLE,
                "parameters": {
                    "epsilon": {
                        "min": 0.1, "max": 10.0, "step": 0.1, "default": 1.0,
                        "description": "Simplification tolerance"
                    }
                }
            },
            "bezier_fitting": {
                "name": "Bezier Curve Fitting",
                "description": "Smooth curve approximation",
                "available": BEZIER_LIB_AVAILABLE,
                "parameters": {
                    "max_error": {
                        "min": 0.5, "max": 5.0, "step": 0.1, "default": 2.0,
                        "description": "Maximum fitting error"
                    }
                }
            }
        }
        
        return options


class CenterlineTracer:
    """Enhanced centerline tracing with multiple algorithm options."""
    
    def __init__(self, method: str = "zhang_suen"):
        """Initialize with specified skeletonization method."""
        self.method = method
        self.available_methods = SkeletonizationMethod.get_available_methods()
        
    def trace_centerline(self, binary_image: np.ndarray, 
                        method_params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Trace centerline using specified method."""
        if method_params is None:
            method_params = {}
            
        if self.method == "zhang_suen":
            return SkeletonizationMethod.zhang_suen(binary_image)
        elif self.method == "medial_axis":
            return SkeletonizationMethod.medial_axis_transform(binary_image)
        elif self.method == "morphological_thin":
            return SkeletonizationMethod.morphological_thin(binary_image)
        elif self.method == "distance_based":
            threshold_ratio = method_params.get("threshold_ratio", 0.7)
            return SkeletonizationMethod.distance_based_skeleton(binary_image, threshold_ratio)
        else:
            # Default to Zhang-Suen
            return SkeletonizationMethod.zhang_suen(binary_image)
    
    def extract_paths(self, skeleton: np.ndarray, 
                     use_skan: bool = True,
                     min_path_length: int = 5) -> List[List[Tuple[float, float]]]:
        """Extract paths from skeleton using best available method."""
        
        # Try Skan first if available and requested
        if use_skan and SKAN_AVAILABLE:
            paths = AdvancedSkeletonAnalyzer.extract_paths_skan(skeleton)
            if paths:
                # Filter by minimum length
                return [path for path in paths if len(path) >= min_path_length]
        
        # Fallback to basic component-based extraction
        return self._extract_paths_components(skeleton, min_path_length)
    
    def _extract_paths_components(self, skeleton: np.ndarray, 
                                 min_path_length: int) -> List[List[Tuple[float, float]]]:
        """Extract paths using connected component analysis."""
        # Find connected components
        num_labels, labels = cv2.connectedComponents(skeleton.astype(np.uint8))
        
        paths = []
        for label in range(1, num_labels):
            component_mask = (labels == label)
            component_pixels = np.where(component_mask)
            
            if len(component_pixels[0]) < min_path_length:
                continue
            
            # Simple path tracing through component
            path = [(float(x), float(y)) for y, x in zip(component_pixels[0], component_pixels[1])]
            
            # Sort by connectivity (simple version)
            if len(path) >= min_path_length:
                paths.append(path)
        
        return paths
    
    def analyze_skeleton(self, skeleton: np.ndarray) -> Dict[str, Any]:
        """Comprehensive skeleton analysis."""
        analysis = {
            "basic_stats": self._basic_skeleton_stats(skeleton),
            "method_used": self.method
        }
        
        # Add advanced analysis if Skan is available
        skan_analysis = AdvancedSkeletonAnalyzer.analyze_skeleton_skan(skeleton)
        if skan_analysis:
            analysis["advanced_stats"] = skan_analysis
        
        return analysis
    
    def _basic_skeleton_stats(self, skeleton: np.ndarray) -> Dict[str, Any]:
        """Calculate basic skeleton statistics."""
        skeleton_pixels = np.sum(skeleton > 0)
        total_pixels = skeleton.size
        
        return {
            "skeleton_pixels": int(skeleton_pixels),
            "skeleton_density": float(skeleton_pixels / total_pixels),
            "image_size": skeleton.shape,
            "skeleton_ratio": float(skeleton_pixels / total_pixels) if total_pixels > 0 else 0.0
        }


class AlgorithmBenchmark:
    """Benchmark different algorithms for performance comparison."""
    
    @staticmethod
    def benchmark_skeletonization_methods(binary_image: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Benchmark all available skeletonization methods."""
        import time
        
        results = {}
        methods = SkeletonizationMethod.get_available_methods()
        
        for method_name, method_info in methods.items():
            try:
                start_time = time.time()
                
                # Apply method
                if method_name == "zhang_suen":
                    skeleton = SkeletonizationMethod.zhang_suen(binary_image)
                elif method_name == "medial_axis":
                    skeleton = SkeletonizationMethod.medial_axis_transform(binary_image)
                elif method_name == "morphological_thin":
                    skeleton = SkeletonizationMethod.morphological_thin(binary_image)
                elif method_name == "distance_based":
                    skeleton = SkeletonizationMethod.distance_based_skeleton(binary_image)
                else:
                    continue
                
                processing_time = time.time() - start_time
                
                # Calculate metrics
                skeleton_pixels = np.sum(skeleton > 0)
                
                results[method_name] = {
                    "processing_time": processing_time,
                    "skeleton_pixels": int(skeleton_pixels),
                    "skeleton_density": float(skeleton_pixels / binary_image.size),
                    "method_info": method_info,
                    "success": True
                }
                
            except Exception as e:
                results[method_name] = {
                    "success": False,
                    "error": str(e),
                    "method_info": method_info
                }
        
        return results
    
    @staticmethod
    def benchmark_curve_fitting_methods(paths: List[List[Tuple[float, float]]]) -> Dict[str, Dict[str, Any]]:
        """Benchmark curve fitting methods."""
        import time
        
        if not paths:
            return {}
        
        results = {}
        
        # Test RDP simplification
        try:
            start_time = time.time()
            simplified_paths = []
            original_points = 0
            simplified_points = 0
            
            for path in paths:
                original_points += len(path)
                simplified_path = AdvancedCurveFitting.simplify_rdp(path, epsilon=1.0)
                simplified_points += len(simplified_path)
                simplified_paths.append(simplified_path)
            
            processing_time = time.time() - start_time
            
            results["rdp_simplification"] = {
                "processing_time": processing_time,
                "original_points": original_points,
                "simplified_points": simplified_points,
                "reduction_ratio": (original_points - simplified_points) / original_points if original_points > 0 else 0,
                "available": RDP_AVAILABLE,
                "success": True
            }
            
        except Exception as e:
            results["rdp_simplification"] = {
                "success": False,
                "error": str(e),
                "available": RDP_AVAILABLE
            }
        
        # Test Bezier fitting
        try:
            start_time = time.time()
            bezier_curves = []
            
            for path in paths[:3]:  # Test on first few paths only
                curves = AdvancedCurveFitting.fit_bezier_curves_advanced(path)
                bezier_curves.extend(curves)
            
            processing_time = time.time() - start_time
            
            results["bezier_fitting"] = {
                "processing_time": processing_time,
                "curves_generated": len(bezier_curves),
                "available": BEZIER_LIB_AVAILABLE,
                "success": True
            }
            
        except Exception as e:
            results["bezier_fitting"] = {
                "success": False,
                "error": str(e),
                "available": BEZIER_LIB_AVAILABLE
            }
        
        return results