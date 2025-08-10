"""Enhanced centerline tracing engine with multi-threshold optimization, junction awareness, and Bezier smoothing."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from skimage.morphology import skeletonize, thin
from skimage.filters import gaussian, median
from skimage import exposure
import cv2
from PIL import Image, ImageOps

# Graph-based skeleton analysis for efficient path extraction
try:
    import sknw
    SKNW_AVAILABLE = True
except ImportError:
    SKNW_AVAILABLE = False

from .base import TracingEngine

# Import new enhancement utilities
try:
    from utils.junction_analysis import JunctionAnalyzer
    JUNCTION_ANALYSIS_AVAILABLE = True
except ImportError:
    JUNCTION_ANALYSIS_AVAILABLE = False

try:
    from utils.bezier_fitting import BezierFitter
    BEZIER_FITTING_AVAILABLE = True
except ImportError:
    BEZIER_FITTING_AVAILABLE = False

try:
    from utils.stroke_analysis import StrokeAnalyzer
    ENHANCED_STROKE_ANALYSIS_AVAILABLE = True
except ImportError:
    ENHANCED_STROKE_ANALYSIS_AVAILABLE = False


class PathQualityMetrics:
    """Calculate and analyze path quality metrics."""
    
    @staticmethod
    def calculate_metrics(paths: List[List[Tuple[float, float]]], 
                         original_image: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calculate comprehensive path quality metrics."""
        if not paths:
            return {
                'total_length': 0.0,
                'num_segments': 0,
                'num_paths': 0,
                'avg_path_length': 0.0,
                'smoothness_score': 0.0,
                'connectivity_score': 0.0,
                'coverage_ratio': 0.0,
                'quality_score': 0.0
            }
        
        # Basic metrics
        total_length = 0.0
        total_segments = 0
        num_paths = len(paths)
        
        # Calculate path lengths and segments
        for path in paths:
            if len(path) < 2:
                continue
            
            path_length = 0.0
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                path_length += np.sqrt(dx*dx + dy*dy)
            
            total_length += path_length
            total_segments += len(path) - 1
        
        avg_path_length = total_length / num_paths if num_paths > 0 else 0.0
        
        # Smoothness score (lower curvature = higher smoothness)
        smoothness_score = PathQualityMetrics._calculate_smoothness(paths)
        
        # Connectivity score (fewer paths with longer lengths = better)
        connectivity_score = PathQualityMetrics._calculate_connectivity(paths)
        
        # Coverage ratio (if original image provided)
        coverage_ratio = 0.0
        if original_image is not None:
            coverage_ratio = PathQualityMetrics._calculate_coverage(paths, original_image)
        
        # Overall quality score (inspired by Inkscape method)
        # Prioritize: longer total length + fewer segments + better connectivity
        quality_score = (
            (total_length / 1000.0) * 0.4 +  # Normalize and weight total length
            (1.0 / max(1, total_segments / 100.0)) * 0.3 +  # Inverse of segment density
            connectivity_score * 0.2 +
            smoothness_score * 0.1
        )
        
        return {
            'total_length': total_length,
            'num_segments': total_segments,
            'num_paths': num_paths,
            'avg_path_length': avg_path_length,
            'smoothness_score': smoothness_score,
            'connectivity_score': connectivity_score,
            'coverage_ratio': coverage_ratio,
            'quality_score': quality_score
        }
    
    @staticmethod
    def _calculate_smoothness(paths: List[List[Tuple[float, float]]]) -> float:
        """Calculate smoothness score based on path curvature."""
        if not paths:
            return 0.0
        
        total_curvature = 0.0
        total_points = 0
        
        for path in paths:
            if len(path) < 3:
                continue
            
            for i in range(1, len(path) - 1):
                # Calculate angle between consecutive segments
                p1, p2, p3 = path[i-1], path[i], path[i+1]
                
                # Vectors
                v1 = (p2[0] - p1[0], p2[1] - p1[1])
                v2 = (p3[0] - p2[0], p3[1] - p2[1])
                
                # Calculate angle between vectors
                dot_product = v1[0] * v2[0] + v1[1] * v2[1]
                mag1 = np.sqrt(v1[0]**2 + v1[1]**2)
                mag2 = np.sqrt(v2[0]**2 + v2[1]**2)
                
                if mag1 > 0 and mag2 > 0:
                    cos_angle = dot_product / (mag1 * mag2)
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle = np.arccos(cos_angle)
                    curvature = abs(np.pi - angle)  # Higher curvature = more deviation from straight
                    total_curvature += curvature
                    total_points += 1
        
        if total_points == 0:
            return 1.0
        
        avg_curvature = total_curvature / total_points
        # Convert to smoothness score (0-1, higher = smoother)
        smoothness = 1.0 / (1.0 + avg_curvature)
        return smoothness
    
    @staticmethod
    def _calculate_connectivity(paths: List[List[Tuple[float, float]]]) -> float:
        """Calculate connectivity score - fewer, longer paths are better."""
        if not paths:
            return 0.0
        
        # Ideal case: one long path
        # Penalty for having many short paths
        total_length = sum(
            sum(np.sqrt((path[i][0] - path[i-1][0])**2 + (path[i][1] - path[i-1][1])**2)
                for i in range(1, len(path))) if len(path) > 1 else 0
            for path in paths
        )
        
        if total_length == 0:
            return 0.0
        
        num_paths = len(paths)
        avg_path_length = total_length / num_paths
        
        # Score based on ratio of average path length to number of paths
        # Fewer paths with longer average length = higher score
        connectivity = min(1.0, avg_path_length / (num_paths * 10.0))
        return connectivity
    
    @staticmethod
    def _calculate_coverage(paths: List[List[Tuple[float, float]]], 
                          original_image: np.ndarray) -> float:
        """Calculate how well paths cover the original image."""
        if not paths or original_image.size == 0:
            return 0.0
        
        # Create a rasterized version of the paths
        height, width = original_image.shape[:2]
        path_image = np.zeros((height, width), dtype=np.uint8)
        
        for path in paths:
            if len(path) < 2:
                continue
            
            for i in range(1, len(path)):
                x1, y1 = int(path[i-1][0]), int(path[i-1][1])
                x2, y2 = int(path[i][0]), int(path[i][1])
                
                # Ensure coordinates are within bounds
                x1, y1 = max(0, min(width-1, x1)), max(0, min(height-1, y1))
                x2, y2 = max(0, min(width-1, x2)), max(0, min(height-1, y2))
                
                cv2.line(path_image, (x1, y1), (x2, y2), 255, 1)
        
        # Calculate overlap with original foreground pixels
        if len(original_image.shape) == 3:
            original_gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = original_image
        
        foreground_pixels = np.sum(original_gray > 127)
        if foreground_pixels == 0:
            return 0.0
        
        overlap_pixels = np.sum((path_image > 0) & (original_gray > 127))
        coverage = overlap_pixels / foreground_pixels
        
        return min(1.0, coverage)


class EnhancedCenterlineEngine(TracingEngine):
    """Enhanced centerline tracing with multi-threshold optimization, junction awareness, and Bezier smoothing."""
    
    def __init__(self, **config):
        """Initialize enhanced centerline engine with optional advanced features."""
        super().__init__(**config)
        
        # Initialize advanced feature analyzers if available
        self.junction_analyzer = None
        self.bezier_fitter = None
        self.enhanced_stroke_analyzer = None
        
        if JUNCTION_ANALYSIS_AVAILABLE:
            self.junction_analyzer = JunctionAnalyzer()
            
        if BEZIER_FITTING_AVAILABLE:
            max_error = config.get("bezier_max_error", 2.0)
            min_segment = config.get("bezier_min_segment_length", 10.0)
            self.bezier_fitter = BezierFitter(max_error=max_error, min_segment_length=min_segment)
            
        if ENHANCED_STROKE_ANALYSIS_AVAILABLE:
            self.enhanced_stroke_analyzer = StrokeAnalyzer()
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            # Multi-threshold optimization (reduced complexity for line drawings)
            "use_multi_threshold": True,
            "threshold_range": (80, 180),  # More conservative range
            "threshold_steps": 5,  # Fewer steps to reduce over-optimization
            
            # Preprocessing (simplified for line drawings)
            "enhance_contrast": False,  # Disable aggressive contrast enhancement
            "equalize_illumination": False,  # Disable illumination equalization that can merge lines
            "apply_median_filter": True,
            "median_kernel_size": 3,
            
            # Skeletonization
            "smoothing_sigma": 0.8,
            "skeleton_method": "skeletonize",
            
            # Path processing (conservative for line drawings)
            "min_path_length": 10,
            "douglas_peucker_epsilon": 1.0,
            "connect_endpoints": False,  # Disabled by default to prevent spurious connections
            "endpoint_distance": 2.0,  # Reduced distance for precision
            
            # Quality optimization
            "quality_weight_length": 0.4,
            "quality_weight_segments": 0.3,
            "quality_weight_connectivity": 0.2,
            "quality_weight_smoothness": 0.1,
            
            # Line drawing mode
            "line_drawing_mode": True,  # Optimize for line drawings vs filled shapes
            "disable_auto_inversion": False,  # Allow manual control of inversion detection
            
            # Advanced features (new)
            "enable_junction_analysis": True,  # Use junction-aware path tracing
            "junction_min_path_length": 5,
            
            "enable_bezier_smoothing": False,  # Disabled by default for compatibility
            "bezier_max_error": 2.0,
            "bezier_min_segment_length": 10.0,
            "bezier_adaptive": True,
            
            "enable_enhanced_stroke_analysis": True,  # Use improved stroke analysis
            "stroke_clustering_method": "kmeans",
            "stroke_use_interpolation": True,
            "stroke_filter_outliers": True,
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using enhanced centerline extraction with multi-threshold optimization and advanced features."""
        import time
        start_time = time.time()
        
        config = {**self.get_default_config(), **self.config}
        
        print(f"🎯 Starting enhanced centerline tracing on {image.shape} image...")
        
        # Enhanced preprocessing
        print("📋 Applying enhanced preprocessing...")
        preprocessed_image = self._enhanced_preprocessing(image, config)
        
        # Store original for stroke analysis
        original_for_analysis = image.copy()
        
        if config["use_multi_threshold"]:
            paths = self._multi_threshold_trace(preprocessed_image, config)
        else:
            paths = self._single_threshold_trace(preprocessed_image, config)
        
        if not paths:
            print("❌ No paths extracted from tracing")
            return []
        
        print(f"📊 Initial extraction: {len(paths)} paths")
        
        # Apply advanced features if enabled and available
        paths = self._apply_advanced_features(paths, original_for_analysis, config)
        
        total_time = time.time() - start_time
        print(f"🎉 Enhanced centerline tracing complete: {len(paths)} paths in {total_time:.1f}s")
        
        return paths
    
    def _apply_advanced_features(self, paths: List[List[Tuple[float, float]]], 
                               original_image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Apply advanced features like junction analysis, stroke analysis, and Bezier smoothing."""
        if not paths:
            return paths
        
        # Enhanced stroke analysis
        if config.get("enable_enhanced_stroke_analysis", True) and self.enhanced_stroke_analyzer:
            print("📏 Applying enhanced stroke weight analysis...")
            try:
                clustering_method = config.get("stroke_clustering_method", "kmeans")
                stroke_analysis = self.enhanced_stroke_analyzer.analyze_stroke_weights(
                    original_image, paths, clustering_method=clustering_method)
                
                stats = stroke_analysis["statistics"]
                print(f"   Enhanced stroke analysis: {stats['num_groups']} groups, "
                      f"range {stats['thickness_stats']['min']:.1f}-{stats['thickness_stats']['max']:.1f}px")
                
                # Store results for later use (e.g., SVG export)
                self._stroke_analysis_results = stroke_analysis
            except Exception as e:
                print(f"   ⚠️ Enhanced stroke analysis failed: {str(e)}")
        
        # Bezier smoothing
        if config.get("enable_bezier_smoothing", False) and self.bezier_fitter:
            print("🌊 Applying Bezier curve smoothing...")
            try:
                original_points = sum(len(path) for path in paths)
                smoothed_paths = self.bezier_fitter.smooth_all_paths(paths)
                smoothed_points = sum(len(path) for path in smoothed_paths)
                
                print(f"   Bezier smoothing: {original_points:,} → {smoothed_points:,} points")
                paths = smoothed_paths
            except Exception as e:
                print(f"   ⚠️ Bezier smoothing failed: {str(e)}")
        
        return paths
    
    def get_stroke_analysis_results(self) -> Optional[Dict[str, Any]]:
        """Get enhanced stroke analysis results from the last trace operation."""
        return getattr(self, '_stroke_analysis_results', None)
    
    def _enhanced_preprocessing(self, image: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Apply enhanced preprocessing with line drawing mode support."""
        # Convert to grayscale first (without thresholding)
        if len(image.shape) == 3:
            # Convert RGB to grayscale using standard weights
            processed = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            processed = image.astype(np.uint8)
        
        print(f"📋 Grayscale conversion: range {processed.min()}-{processed.max()}, mean {processed.mean():.1f}")
        
        # Line drawing mode uses simplified preprocessing
        if config.get("line_drawing_mode", True):
            return self._simple_preprocessing_for_lines(processed, config)
        else:
            return self._full_preprocessing(processed, config)
    
    def _simple_preprocessing_for_lines(self, processed: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Simplified preprocessing optimized for line drawings."""
        print("🎨 Using line drawing mode - simplified preprocessing")
        
        # Only apply inversion detection if not disabled
        if not config.get("disable_auto_inversion", False):
            mean_val = processed.mean()
            dark_pixels = np.sum(processed < 50)
            dark_ratio = dark_pixels / processed.size
            
            # More conservative inversion detection for line drawings
            if mean_val < 80 and dark_ratio > 0.85:
                print(f"🔄 Detected light-on-dark line drawing (mean={mean_val:.1f}, {dark_ratio:.1%} dark pixels)")
                processed = 255 - processed
                print(f"   After inversion: range {processed.min()}-{processed.max()}, mean {processed.mean():.1f}")
        
        # Apply only noise reduction for line drawings
        if config.get("apply_median_filter", True):
            kernel_size = config.get("median_kernel_size", 3)
            processed = median(processed, np.ones((kernel_size, kernel_size)))
            processed = (processed * 255).astype(np.uint8)
            print(f"🔧 Applied median filter: range {processed.min()}-{processed.max()}")
        
        print(f"✅ Simple preprocessing complete: range {processed.min()}-{processed.max()}")
        return processed
    
    def _full_preprocessing(self, processed: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Full preprocessing for complex images (non-line drawings)."""
        print("🖼️ Using full preprocessing mode")
        
        # Detect light-on-dark images by analyzing the raw grayscale values
        mean_val = processed.mean()
        dark_pixels = np.sum(processed < 50)  # Very dark pixels
        total_pixels = processed.size
        dark_ratio = dark_pixels / total_pixels
        
        print(f"🔍 Image analysis: mean={mean_val:.1f}, dark_ratio={dark_ratio:.2f}")
        
        # If image is mostly dark with light features, invert it
        if mean_val < 100 and dark_ratio > 0.8:
            print(f"🔄 Detected light-on-dark image (mean={mean_val:.1f}, {dark_ratio:.1%} dark pixels)")
            processed = 255 - processed
            print(f"   After inversion: range {processed.min()}-{processed.max()}, mean {processed.mean():.1f}")
        
        # Convert to PIL Image for advanced operations
        pil_image = Image.fromarray(processed, mode='L')
        
        # Apply contrast enhancement (like Inkscape's autocontrast)
        if config.get("enhance_contrast", True):
            pil_image = ImageOps.autocontrast(pil_image)
            processed = np.array(pil_image)
            print(f"✨ Applied contrast enhancement: range {processed.min()}-{processed.max()}")
        
        # Equalize illumination
        if config.get("equalize_illumination", True):
            processed = exposure.equalize_adapthist(processed)
            processed = (processed * 255).astype(np.uint8)
            print(f"💡 Applied illumination equalization: range {processed.min()}-{processed.max()}")
        
        # Apply median filter for noise reduction
        if config.get("apply_median_filter", True):
            kernel_size = config.get("median_kernel_size", 3)
            processed = median(processed, np.ones((kernel_size, kernel_size)))
            processed = (processed * 255).astype(np.uint8)
            print(f"🔧 Applied median filter: range {processed.min()}-{processed.max()}")
        
        print(f"✅ Full preprocessing complete: range {processed.min()}-{processed.max()}")
        return processed
    
    def _multi_threshold_trace(self, image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Perform multi-threshold optimization like Inkscape method."""
        import time
        
        threshold_min, threshold_max = config["threshold_range"]
        steps = config["threshold_steps"]
        
        # Adaptive threshold range based on image characteristics
        img_min, img_max = image.min(), image.max()
        img_mean = image.mean()
        img_std = image.std()
        img_range = img_max - img_min
        
        print(f"📊 Image analysis: min={img_min:.1f}, max={img_max:.1f}, mean={img_mean:.1f}, std={img_std:.1f}")
        
        # For heavily preprocessed images, use data-driven threshold selection
        if img_range < 50 or img_std < 20:  # Very low contrast/variance
            print("⚠️ Low contrast/variance detected - using data-driven thresholds")
            # Use percentiles of the image for threshold selection
            thresholds_pct = np.percentile(image.flatten(), [10, 25, 50, 75, 90])
            threshold_min, threshold_max = thresholds_pct[0], thresholds_pct[-1]
            print(f"📊 Percentile-based thresholds: {threshold_min:.0f}-{threshold_max:.0f}")
        elif img_range < 100:  # Low contrast image, adjust thresholds
            # Use adaptive range based on actual image values
            margin = max(10, img_range * 0.2)
            adaptive_min = max(0, img_min + margin)
            adaptive_max = min(255, img_max - margin)
            
            if adaptive_max > adaptive_min:
                threshold_min, threshold_max = adaptive_min, adaptive_max
                print(f"📊 Adaptive thresholds: {threshold_min:.0f}-{threshold_max:.0f} (image range: {img_min}-{img_max})")
        else:
            # For normal contrast images, use mean-centered range
            margin = min(50, img_std)
            threshold_min = max(img_min, img_mean - margin)
            threshold_max = min(img_max, img_mean + margin)
            print(f"📊 Mean-centered thresholds: {threshold_min:.0f}-{threshold_max:.0f} (mean ± {margin:.0f})")
        
        # Limit steps for large images to prevent hanging
        if image.size > 1000000:  # > 1M pixels
            steps = min(steps, 5)
            print(f"⏰ Large image detected, limiting to {steps} threshold steps")
        
        thresholds = np.linspace(threshold_min, threshold_max, steps)
        best_paths = []
        best_quality = -1.0
        best_threshold = threshold_min
        
        print(f"🎯 Testing {len(thresholds)} thresholds: {[int(t) for t in thresholds]}")
        
        for i, threshold in enumerate(thresholds):
            start_time = time.time()
            print(f"   Testing threshold {int(threshold)} ({i+1}/{len(thresholds)})...")
            
            # Adaptive thresholding based on image characteristics
            # For inverted light-on-dark images, lines will be darker than background
            # For normal dark-on-light images, lines will be lighter than background
            
            mean_val = image.mean()
            
            # Smart thresholding - test both directions
            binary_image_above = (image > threshold).astype(np.uint8) * 255
            binary_image_below = (image < threshold).astype(np.uint8) * 255
            
            fg_above = np.sum(binary_image_above > 0)
            fg_below = np.sum(binary_image_below > 0)
            fg_above_pct = fg_above / image.size * 100
            fg_below_pct = fg_below / image.size * 100
            
            # For images with high mean (bright), lines are likely darker (use below threshold)
            # For images with low mean (dark), lines are likely brighter (use above threshold)
            
            if mean_val > 150:  # Bright image - lines likely darker
                preferred_direction = "below"
                preferred_fg = fg_below
                preferred_pct = fg_below_pct
                backup_direction = "above"
                backup_fg = fg_above
                backup_pct = fg_above_pct
            else:  # Dark image - lines likely brighter
                preferred_direction = "above"
                preferred_fg = fg_above
                preferred_pct = fg_above_pct
                backup_direction = "below"
                backup_fg = fg_below
                backup_pct = fg_below_pct
            
            # Choose thresholding direction with better handling of edge cases
            if 0.1 <= preferred_pct <= 50:  # Preferred direction gives reasonable foreground
                binary_image = binary_image_below if preferred_direction == "below" else binary_image_above
                fg_pixels = preferred_fg
                direction = preferred_direction
            elif 0.1 <= backup_pct <= 50:  # Backup direction gives reasonable foreground
                binary_image = binary_image_below if backup_direction == "below" else binary_image_above
                fg_pixels = backup_fg
                direction = backup_direction
            else:
                # If both directions give extreme results, try to pick the better one
                print(f"   ⚠️ Extreme thresholding results: above={fg_above_pct:.1f}%, below={fg_below_pct:.1f}%")
                
                # If one direction gives much less foreground (but still some), prefer it
                if fg_above_pct < fg_below_pct and fg_above > image.size * 0.001:  # At least 0.1% foreground
                    binary_image = binary_image_above
                    fg_pixels = fg_above
                    direction = "above"
                elif fg_below_pct < fg_above_pct and fg_below > image.size * 0.001:  # At least 0.1% foreground
                    binary_image = binary_image_below
                    fg_pixels = fg_below
                    direction = "below"
                elif fg_above > 0:
                    # Last resort - pick above if it has any pixels
                    binary_image = binary_image_above
                    fg_pixels = fg_above
                    direction = "above"
                else:
                    # Very last resort - pick below
                    binary_image = binary_image_below
                    fg_pixels = fg_below
                    direction = "below"
            
            print(f"   📊 Threshold {int(threshold)} ({direction}): {fg_pixels} pixels ({fg_pixels/image.size*100:.1f}%)")
            
            # Quick check - if no foreground pixels, skip
            if fg_pixels == 0:
                print(f"   ❌ No foreground pixels at threshold {int(threshold)}")
                continue
            
            # Apply skeletonization and path tracing
            paths = self._trace_with_threshold(binary_image, config)
            elapsed = time.time() - start_time
            
            if not paths:
                print(f"   ❌ No paths generated at threshold {int(threshold)} ({elapsed:.1f}s)")
                continue
            
            print(f"   ✅ {len(paths)} paths generated at threshold {int(threshold)} ({elapsed:.1f}s)")
            
            # Calculate quality metrics
            try:
                metrics = PathQualityMetrics.calculate_metrics(paths, image)
                quality_score = metrics['quality_score']
                print(f"   📊 Quality score: {quality_score:.3f}")
            except Exception as e:
                print(f"   ⚠️ Quality calculation failed: {str(e)}")
                quality_score = len(paths) / 1000.0  # Fallback scoring
            
            # Update best result if this is better
            if quality_score > best_quality:
                best_quality = quality_score
                best_paths = paths
                best_threshold = threshold
                print(f"   🎉 New best result! Quality: {quality_score:.3f}")
        
        if best_paths:
            print(f"✅ Multi-threshold complete: {len(best_paths)} paths, best threshold: {int(best_threshold)}")
        else:
            print(f"❌ Multi-threshold failed: No valid results from any threshold")
            
            # Fallback: Try with simpler preprocessing
            print("🔄 Trying fallback with simpler preprocessing...")
            try:
                # Use basic grayscale conversion and simple threshold
                if len(image.shape) == 3:
                    simple_gray = np.mean(image, axis=2).astype(np.uint8)
                else:
                    simple_gray = image.astype(np.uint8)
                
                # Try a few simple thresholds
                for simple_thresh in [50, 127, 200]:
                    binary_simple = (simple_gray > simple_thresh).astype(np.uint8) * 255
                    fg_pct = np.sum(binary_simple > 0) / binary_simple.size * 100
                    
                    if 1.0 <= fg_pct <= 30.0:  # Reasonable foreground percentage
                        print(f"   🎯 Trying simple threshold {simple_thresh} ({fg_pct:.1f}% foreground)")
                        fallback_paths = self._trace_with_threshold(binary_simple, config)
                        
                        if fallback_paths:
                            print(f"   ✅ Fallback successful: {len(fallback_paths)} paths")
                            return fallback_paths
                
                print("   ❌ Fallback also failed")
            except Exception as e:
                print(f"   ❌ Fallback error: {str(e)}")
        
        return best_paths
    
    def _single_threshold_trace(self, image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Perform single threshold tracing (fallback method)."""
        # Use middle of threshold range
        threshold_min, threshold_max = config["threshold_range"]
        threshold = (threshold_min + threshold_max) // 2
        
        binary_image = (image > threshold).astype(np.uint8) * 255
        return self._trace_with_threshold(binary_image, config)
    
    def _trace_with_threshold(self, binary_image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Trace paths from binary image using skeletonization."""
        # Apply smoothing if requested
        if config["smoothing_sigma"] > 0:
            smoothed = gaussian(binary_image.astype(float), sigma=config["smoothing_sigma"])
            binary_image = (smoothed > 0.5 * np.max(smoothed)).astype(np.uint8) * 255
        
        # Convert to binary for skeletonization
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
        
        # Connect nearby endpoints if requested (using conservative method)
        if config["connect_endpoints"]:
            paths = self._connect_endpoints_conservative(paths, config["endpoint_distance"])
        
        return paths
    
    def _extract_paths_from_skeleton(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Extract continuous paths from skeletonized image using best available method.
        
        Priority order:
        1. Junction-aware analysis (if enabled and available)
        2. sknw graph-based extraction 
        3. Improved component tracing (fallback)
        """
        import time
        start_time = time.time()
        
        print("🔍 Extracting paths from skeleton...")
        
        # Use junction-aware analysis if enabled and available
        if (config.get("enable_junction_analysis", True) and 
            JUNCTION_ANALYSIS_AVAILABLE and self.junction_analyzer):
            try:
                print("🔗 Using junction-aware path extraction...")
                junction_start = time.time()
                
                # Analyze skeleton structure
                analysis = self.junction_analyzer.analyze_skeleton_junctions(skeleton)
                stats = self.junction_analyzer.get_junction_statistics(analysis)
                
                print(f"   Junction analysis: {stats['num_junctions']} junctions, "
                      f"{stats['num_endpoints']} endpoints")
                
                # Extract junction-aware paths
                min_length = config.get("junction_min_path_length", 5)
                paths = self.junction_analyzer.extract_junction_aware_paths(skeleton, min_length)
                
                junction_time = time.time() - junction_start
                total_time = time.time() - start_time
                print(f"✅ Junction-aware extraction complete: {len(paths)} paths in {total_time:.3f}s")
                
                return paths
                
            except Exception as e:
                print(f"⚠️ Junction-aware extraction failed: {str(e)}")
                print("   Falling back to graph-based extraction...")
        
        # Use graph-based approach if sknw is available
        if SKNW_AVAILABLE:
            try:
                paths = self._extract_paths_with_sknw(skeleton, config)
                total_time = time.time() - start_time
                print(f"✅ Graph-based path extraction complete: {len(paths)} paths in {total_time:.3f}s")
                return paths
            except Exception as e:
                print(f"⚠️ Graph-based extraction failed: {str(e)}")
                print("   Falling back to improved component tracing...")
        
        # Fallback to improved component tracing
        return self._extract_paths_legacy_improved(skeleton, config)
    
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
    
    def _extract_paths_legacy_improved(self, skeleton: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Legacy path extraction using improved component tracing.
        
        This is the enhanced implementation kept for compatibility.
        Performance may be poor on complex skeletons.
        """
        import time
        
        paths = []
        start_time = time.time()
        
        print("   Using legacy improved component approach...")
        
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
            
            # Skip very small components early (adaptive threshold)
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
                component_paths = self._trace_skeleton_component_improved(component_mask)
                component_time = time.time() - component_start
                
                # Warn about slow components
                if component_time > 1.0:
                    print(f"   ⚠️ Component {label} took {component_time:.1f}s (size: {component_size} pixels)")
                
                if component_paths:
                    paths.extend(component_paths)
                    processed += 1
                
            except Exception as e:
                print(f"   ❌ Component {label} failed: {str(e)}")
                continue
        
        total_time = time.time() - start_time
        print(f"✅ Legacy improved path extraction complete: {len(paths)} paths from {processed} components in {total_time:.1f}s")
        if skipped > 0:
            print(f"   Skipped {skipped} small components")
        
        return paths
    
    def _trace_skeleton_component_improved(self, component_mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Improved skeleton component tracing that handles branches better."""
        # Get all skeleton pixels
        skeleton_pixels = np.where(component_mask)
        if len(skeleton_pixels[0]) == 0:
            return []
        
        # Convert to set of (y, x) coordinates for fast lookup
        pixels = set(zip(skeleton_pixels[0], skeleton_pixels[1]))
        
        if len(pixels) == 1:
            # Single pixel - return as minimal path
            y, x = next(iter(pixels))
            return [[(float(x), float(y))]]
        
        # Analyze pixel connectivity to handle branches
        pixel_neighbors = {}
        for y, x in pixels:
            neighbors = []
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in pixels:
                        neighbors.append((ny, nx))
            pixel_neighbors[(y, x)] = neighbors
        
        # Find endpoints (pixels with only one neighbor) and junctions (3+ neighbors)
        endpoints = [(y, x) for (y, x), neighbors in pixel_neighbors.items() if len(neighbors) == 1]
        junctions = [(y, x) for (y, x), neighbors in pixel_neighbors.items() if len(neighbors) >= 3]
        
        paths = []
        visited = set()
        
        # If we have endpoints, trace from each endpoint
        if endpoints:
            for start in endpoints:
                if start in visited:
                    continue
                path = self._trace_path_from_point(start, pixels, pixel_neighbors, visited)
                if len(path) >= 2:
                    paths.append([(float(x), float(y)) for y, x in path])
        
        # Handle any remaining unvisited pixels (loops or complex structures)
        for pixel in pixels:
            if pixel not in visited:
                path = self._trace_path_from_point(pixel, pixels, pixel_neighbors, visited)
                if len(path) >= 2:
                    paths.append([(float(x), float(y)) for y, x in path])
        
        return paths if paths else [[(float(x), float(y)) for y, x in pixels]]
    
    def _trace_path_from_point(self, start: Tuple[int, int], pixels: set, 
                              pixel_neighbors: Dict, visited: set) -> List[Tuple[int, int]]:
        """Trace a path from a starting point."""
        if start in visited:
            return []
        
        path = [start]
        visited.add(start)
        current = start
        
        while True:
            # Find next unvisited neighbor
            next_pixel = None
            for neighbor in pixel_neighbors[current]:
                if neighbor not in visited:
                    next_pixel = neighbor
                    break
            
            if not next_pixel:
                break
            
            path.append(next_pixel)
            visited.add(next_pixel)
            current = next_pixel
        
        return path
    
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