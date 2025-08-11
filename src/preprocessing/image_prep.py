"""Advanced image preprocessing utilities for tracing preparation."""

from typing import Tuple, Optional, List, Dict, Any, Callable, Union
import numpy as np
from PIL import Image
import cv2
from scipy import ndimage
from skimage import filters, morphology, restoration
from dataclasses import dataclass
from enum import Enum


class FilterType(Enum):
    """Types of noise reduction filters."""
    GAUSSIAN = "gaussian"
    BILATERAL = "bilateral"
    MEDIAN = "median" 
    NON_LOCAL_MEANS = "non_local_means"
    GUIDED = "guided"


class ThresholdMethod(Enum):
    """Thresholding methods."""
    OTSU = "otsu"
    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    TRIANGLE = "triangle"
    YEN = "yen"
    MULTIOTSU = "multiotsu"


class MorphologyOperation(Enum):
    """Morphological operations."""
    OPENING = "opening"
    CLOSING = "closing"
    GRADIENT = "gradient"
    TOPHAT = "tophat"
    BLACKHAT = "blackhat"
    DILATION = "dilation"
    EROSION = "erosion"


@dataclass
class ProcessingStep:
    """Represents a single processing step in the pipeline."""
    name: str
    operation: str
    parameters: Dict[str, Any]
    enabled: bool = True
    description: str = ""


@dataclass 
class ProcessingResult:
    """Result of a processing operation with metadata."""
    image: np.ndarray
    step_name: str
    processing_time: float
    parameters_used: Dict[str, Any]
    quality_metrics: Dict[str, float] = None


class AdvancedImagePreprocessor:
    """Advanced image preprocessing with visual pipeline support and parameter control."""
    
    def __init__(self):
        """Initialize advanced image preprocessor."""
        self.processing_pipeline: List[ProcessingStep] = []
        self.processing_history: List[ProcessingResult] = []
        self.current_image: Optional[np.ndarray] = None
        self._setup_default_presets()
    
    def _setup_default_presets(self):
        """Set up default processing presets for different use cases."""
        self.presets = {
            "line_art": [
                ProcessingStep("resize", "resize", {"max_dimension": 2048}, True, "Resize for processing speed"),
                ProcessingStep("denoise", "filter", {"type": "bilateral", "d": 9, "sigma_color": 75, "sigma_space": 75}, True, "Remove noise while preserving edges"),
                ProcessingStep("threshold", "threshold", {"method": "adaptive_gaussian", "block_size": 11, "c": 2}, True, "Adaptive thresholding for uneven lighting"),
                ProcessingStep("clean", "morphology", {"operation": "opening", "kernel_size": 3, "kernel_shape": "ellipse"}, True, "Remove small noise spots"),
                ProcessingStep("fill_gaps", "morphology", {"operation": "closing", "kernel_size": 3, "kernel_shape": "ellipse"}, True, "Fill small gaps in lines")
            ],
            "sketch": [
                ProcessingStep("resize", "resize", {"max_dimension": 2048}, True, "Resize for processing"),  
                ProcessingStep("enhance", "contrast_enhance", {"clip_limit": 2.0, "tile_grid_size": (8,8)}, True, "Enhance contrast"),
                ProcessingStep("denoise", "filter", {"type": "non_local_means", "patch_size": 7, "patch_distance": 11, "h": 0.1}, True, "Advanced denoising"),
                ProcessingStep("threshold", "threshold", {"method": "otsu"}, True, "Automatic thresholding"),
                ProcessingStep("refine", "morphology", {"operation": "opening", "kernel_size": 2, "kernel_shape": "ellipse"}, True, "Refine edges")
            ],
            "technical_drawing": [
                ProcessingStep("resize", "resize", {"max_dimension": 4096}, True, "High resolution processing"),
                ProcessingStep("denoise", "filter", {"type": "gaussian", "sigma": 0.5}, True, "Light smoothing"),
                ProcessingStep("threshold", "threshold", {"method": "triangle"}, True, "Triangle thresholding"),
                ProcessingStep("clean", "morphology", {"operation": "opening", "kernel_size": 2, "kernel_shape": "rectangle"}, True, "Clean technical lines")
            ],
            "artistic": [
                ProcessingStep("resize", "resize", {"max_dimension": 3000}, True, "Artistic processing size"),
                ProcessingStep("enhance", "unsharp_mask", {"radius": 1, "amount": 0.8}, True, "Sharpen details"),
                ProcessingStep("denoise", "filter", {"type": "bilateral", "d": 15, "sigma_color": 80, "sigma_space": 80}, True, "Preserve artistic textures"),
                ProcessingStep("threshold", "threshold", {"method": "yen"}, True, "Artistic thresholding"),
                ProcessingStep("artistic_enhance", "morphology", {"operation": "gradient", "kernel_size": 2, "kernel_shape": "ellipse"}, True, "Enhance artistic edges")
            ]
        }
    
    def load_image(self, filepath: str) -> np.ndarray:
        """Load image from file.
        
        Args:
            filepath: Path to image file
            
        Returns:
            Image as numpy array
        """
        try:
            # Use PIL for better format support
            pil_image = Image.open(filepath)
            
            # Convert to RGB if needed (handles RGBA, P, etc.)
            if pil_image.mode not in ['RGB', 'L']:
                pil_image = pil_image.convert('RGB')
            
            # Convert to numpy array
            image = np.array(pil_image)
            
            return image
            
        except Exception as e:
            raise ValueError(f"Failed to load image from {filepath}: {str(e)}")
    
    def to_binary(self, image: np.ndarray, threshold: int = 127, invert: bool = False) -> np.ndarray:
        """Convert image to binary (black and white).
        
        Args:
            image: Input image
            threshold: Threshold value (0-255)
            invert: If True, invert the binary result
            
        Returns:
            Binary image (0 or 255)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Apply threshold
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
        # Invert if requested
        if invert:
            binary = 255 - binary
        
        return binary
    
    def auto_threshold(self, image: np.ndarray, method: str = "otsu") -> np.ndarray:
        """Apply automatic thresholding to create binary image.
        
        Args:
            image: Input image
            method: Thresholding method ("otsu", "adaptive_mean", "adaptive_gaussian")
            
        Returns:
            Binary image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        if method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive_mean":
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
        elif method == "adaptive_gaussian":
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
        else:
            raise ValueError(f"Unknown thresholding method: {method}")
        
        return binary
    
    def clean_image(self, image: np.ndarray, 
                   remove_noise: bool = True,
                   fill_gaps: bool = True,
                   noise_kernel_size: int = 3,
                   gap_kernel_size: int = 3) -> np.ndarray:
        """Clean binary image by removing noise and filling small gaps.
        
        Args:
            image: Binary input image
            remove_noise: Remove small noise spots
            fill_gaps: Fill small gaps in lines
            noise_kernel_size: Kernel size for noise removal
            gap_kernel_size: Kernel size for gap filling
            
        Returns:
            Cleaned binary image
        """
        cleaned = image.copy()
        
        if remove_noise:
            # Remove small noise spots using opening (erosion followed by dilation)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                             (noise_kernel_size, noise_kernel_size))
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        if fill_gaps:
            # Fill small gaps using closing (dilation followed by erosion)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                             (gap_kernel_size, gap_kernel_size))
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def resize_image(self, image: np.ndarray, 
                    target_size: Optional[Tuple[int, int]] = None,
                    max_dimension: Optional[int] = None,
                    maintain_aspect: bool = True) -> np.ndarray:
        """Resize image for processing.
        
        Args:
            image: Input image  
            target_size: Target (width, height) in pixels
            max_dimension: Maximum dimension (width or height)
            maintain_aspect: Whether to maintain aspect ratio
            
        Returns:
            Resized image
        """
        if target_size:
            if maintain_aspect:
                # Calculate size maintaining aspect ratio
                h, w = image.shape[:2]
                target_w, target_h = target_size
                
                scale = min(target_w / w, target_h / h)
                new_w = int(w * scale)
                new_h = int(h * scale)
                
                return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        elif max_dimension:
            h, w = image.shape[:2]
            max_dim = max(h, w)
            
            if max_dim > max_dimension:
                scale = max_dimension / max_dim
                new_w = int(w * scale)
                new_h = int(h * scale)
                return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        return image
    
    def get_image_info(self, image: np.ndarray) -> dict:
        """Get information about the image.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with image information
        """
        info = {
            "shape": image.shape,
            "dtype": str(image.dtype),
            "channels": len(image.shape) if len(image.shape) == 2 else image.shape[2],
            "min_value": int(np.min(image)),
            "max_value": int(np.max(image)),
            "mean_value": float(np.mean(image))
        }
        
        # Add color space info
        if len(image.shape) == 2:
            info["color_space"] = "Grayscale"
        elif image.shape[2] == 3:
            info["color_space"] = "RGB"
        elif image.shape[2] == 4:
            info["color_space"] = "RGBA"
        else:
            info["color_space"] = f"{image.shape[2]}-channel"
        
        return info
    
    def prepare_for_tracing(self, image: np.ndarray,
                          auto_threshold_method: str = "otsu",
                          invert: bool = False,
                          clean: bool = True,
                          max_size: int = 2000) -> np.ndarray:
        """Complete preprocessing pipeline for tracing.
        
        Args:
            image: Input image
            auto_threshold_method: Method for automatic thresholding
            invert: Whether to invert the binary result
            clean: Whether to apply cleaning operations
            max_size: Maximum dimension for processing
            
        Returns:
            Preprocessed binary image ready for tracing
        """
        # Resize if too large
        processed = self.resize_image(image, max_dimension=max_size)
        
        # Convert to binary using automatic thresholding
        binary = self.auto_threshold(processed, method=auto_threshold_method)
        
        # Invert if requested (to make lines foreground)
        if invert:
            binary = 255 - binary
        
        # Clean the image
        if clean:
            binary = self.clean_image(binary)
        
        return binary
    
    # =================== ADVANCED PREPROCESSING METHODS ===================
    
    def apply_filter(self, image: np.ndarray, filter_type: str, **kwargs) -> np.ndarray:
        """Apply advanced noise reduction filters."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
            
        if filter_type == "bilateral":
            d = kwargs.get("d", 9)
            sigma_color = kwargs.get("sigma_color", 75)
            sigma_space = kwargs.get("sigma_space", 75)
            return cv2.bilateralFilter(gray, d, sigma_color, sigma_space)
            
        elif filter_type == "gaussian":
            sigma = kwargs.get("sigma", 1.0)
            return cv2.GaussianBlur(gray, (0, 0), sigma)
            
        elif filter_type == "median":
            kernel_size = kwargs.get("kernel_size", 5)
            return cv2.medianBlur(gray, kernel_size)
            
        elif filter_type == "non_local_means":
            h = kwargs.get("h", 0.1)
            template_window_size = kwargs.get("patch_size", 7)
            search_window_size = kwargs.get("patch_distance", 11) 
            return cv2.fastNlMeansDenoising(gray, None, h, template_window_size, search_window_size)
            
        elif filter_type == "guided":
            try:
                # Guided filter implementation using OpenCV approximation
                radius = kwargs.get("radius", 8)
                eps = kwargs.get("eps", 0.1)
                return cv2.ximgproc.guidedFilter(gray, gray, radius, eps)
            except AttributeError:
                # Fallback to bilateral filter if guided filter not available
                return cv2.bilateralFilter(gray, 9, 75, 75)
            
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
    
    def apply_advanced_threshold(self, image: np.ndarray, method: str, **kwargs) -> np.ndarray:
        """Apply advanced thresholding methods."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
            
        if method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
            
        elif method == "adaptive_mean":
            block_size = kwargs.get("block_size", 11)
            c = kwargs.get("c", 2)
            return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, c)
            
        elif method == "adaptive_gaussian":
            block_size = kwargs.get("block_size", 11) 
            c = kwargs.get("c", 2)
            return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c)
            
        elif method == "triangle":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
            return binary
            
        elif method == "yen":
            try:
                from skimage.filters import threshold_yen
                threshold = threshold_yen(gray)
                return (gray > threshold).astype(np.uint8) * 255
            except ImportError:
                # Fallback to Otsu if skimage not available
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                return binary
            
        elif method == "multiotsu":
            try:
                from skimage.filters import threshold_multiotsu
                thresholds = threshold_multiotsu(gray, classes=3)
                # Use middle threshold for binary conversion
                binary = (gray > thresholds[0]).astype(np.uint8) * 255
                return binary
            except ImportError:
                # Fallback to Otsu if skimage not available
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                return binary
            
        else:
            raise ValueError(f"Unknown threshold method: {method}")
    
    def apply_morphology(self, image: np.ndarray, operation: str, kernel_size: int = 3, 
                        kernel_shape: str = "ellipse", **kwargs) -> np.ndarray:
        """Apply morphological operations with various kernels."""
        
        # Create kernel
        if kernel_shape == "ellipse":
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        elif kernel_shape == "rectangle":
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        elif kernel_shape == "cross":
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Apply operation
        if operation == "opening":
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == "closing":
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == "gradient":
            return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
        elif operation == "tophat":
            return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        elif operation == "blackhat":
            return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
        elif operation == "dilation":
            return cv2.dilate(image, kernel, iterations=1)
        elif operation == "erosion":
            return cv2.erode(image, kernel, iterations=1)
        else:
            raise ValueError(f"Unknown morphological operation: {operation}")
    
    def apply_contrast_enhancement(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
            
        clip_limit = kwargs.get("clip_limit", 2.0)
        tile_grid_size = kwargs.get("tile_grid_size", (8, 8))
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray)
    
    def apply_unsharp_mask(self, image: np.ndarray, radius: float = 1.0, amount: float = 1.0) -> np.ndarray:
        """Apply unsharp mask for edge enhancement."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
            
        # Create blurred version
        blurred = cv2.GaussianBlur(gray, (0, 0), radius)
        
        # Create unsharp mask
        unsharp = cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)
        return np.clip(unsharp, 0, 255).astype(np.uint8)
    
    # =================== PIPELINE PROCESSING METHODS ===================
    
    def load_preset(self, preset_name: str):
        """Load a preprocessing preset."""
        if preset_name not in self.presets:
            raise ValueError(f"Unknown preset: {preset_name}. Available: {list(self.presets.keys())}")
        
        self.processing_pipeline = self.presets[preset_name].copy()
    
    def add_processing_step(self, step: ProcessingStep, position: Optional[int] = None):
        """Add a processing step to the pipeline."""
        if position is None:
            self.processing_pipeline.append(step)
        else:
            self.processing_pipeline.insert(position, step)
    
    def remove_processing_step(self, step_name: str):
        """Remove a processing step from the pipeline."""
        self.processing_pipeline = [step for step in self.processing_pipeline if step.name != step_name]
    
    def get_pipeline_summary(self) -> List[Dict[str, Any]]:
        """Get a summary of the current processing pipeline."""
        return [
            {
                "name": step.name,
                "operation": step.operation,
                "enabled": step.enabled,
                "description": step.description,
                "parameters": step.parameters
            }
            for step in self.processing_pipeline
        ]
    
    def process_pipeline(self, image: np.ndarray, save_intermediates: bool = True) -> List[ProcessingResult]:
        """Process image through the entire pipeline with timing and quality metrics."""
        import time
        
        self.current_image = image.copy()
        self.processing_history = []
        
        current_image = image.copy()
        
        for step in self.processing_pipeline:
            if not step.enabled:
                continue
                
            start_time = time.time()
            
            try:
                # Apply the processing step
                if step.operation == "resize":
                    current_image = self._apply_resize(current_image, **step.parameters)
                elif step.operation == "filter":
                    filter_params = step.parameters.copy()
                    filter_type = filter_params.pop("type")
                    current_image = self.apply_filter(current_image, filter_type, **filter_params)
                elif step.operation == "threshold":
                    threshold_params = step.parameters.copy()
                    method = threshold_params.pop("method")
                    current_image = self.apply_advanced_threshold(current_image, method, **threshold_params)
                elif step.operation == "morphology":
                    morphology_params = step.parameters.copy()
                    operation = morphology_params.pop("operation")
                    current_image = self.apply_morphology(current_image, operation, **morphology_params)
                elif step.operation == "contrast_enhance":
                    current_image = self.apply_contrast_enhancement(current_image, **step.parameters)
                elif step.operation == "unsharp_mask":
                    current_image = self.apply_unsharp_mask(current_image, **step.parameters)
                else:
                    print(f"Warning: Unknown operation '{step.operation}' in step '{step.name}'")
                    continue
                
                processing_time = time.time() - start_time
                
                # Calculate quality metrics
                quality_metrics = self._calculate_quality_metrics(current_image, step.operation)
                
                # Create result
                result = ProcessingResult(
                    image=current_image.copy() if save_intermediates else current_image,
                    step_name=step.name,
                    processing_time=processing_time,
                    parameters_used=step.parameters.copy(),
                    quality_metrics=quality_metrics
                )
                
                self.processing_history.append(result)
                
            except Exception as e:
                print(f"Error in processing step '{step.name}': {str(e)}")
                continue
        
        return self.processing_history
    
    def _apply_resize(self, image: np.ndarray, max_dimension: int = 2048, **kwargs) -> np.ndarray:
        """Apply resizing operation."""
        return self.resize_image(image, max_dimension=max_dimension)
    
    def _calculate_quality_metrics(self, image: np.ndarray, operation_type: str) -> Dict[str, float]:
        """Calculate quality metrics for processed image."""
        metrics = {}
        
        try:
            # Basic image statistics
            metrics["mean_intensity"] = float(np.mean(image))
            metrics["std_intensity"] = float(np.std(image))
            metrics["contrast"] = float(np.std(image) / (np.mean(image) + 1e-6))
            
            # For binary images, calculate foreground ratio
            if operation_type == "threshold":
                metrics["foreground_ratio"] = float(np.sum(image > 127) / image.size)
            
            # Edge density (useful for line art)
            edges = cv2.Canny(image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 50, 150)
            metrics["edge_density"] = float(np.sum(edges > 0) / edges.size)
            
        except Exception as e:
            print(f"Warning: Could not calculate quality metrics: {e}")
            
        return metrics
    
    def get_processing_result(self, step_name: str) -> Optional[ProcessingResult]:
        """Get the result of a specific processing step."""
        for result in self.processing_history:
            if result.step_name == step_name:
                return result
        return None
    
    def get_final_result(self) -> Optional[np.ndarray]:
        """Get the final processed image."""
        if self.processing_history:
            return self.processing_history[-1].image
        return None


# Keep the original ImagePreprocessor for backward compatibility
class ImagePreprocessor(AdvancedImagePreprocessor):
    """Backward compatibility wrapper for the original ImagePreprocessor."""
    
    def __init__(self):
        super().__init__()
        # Load the line_art preset by default for compatibility
        self.load_preset("line_art")