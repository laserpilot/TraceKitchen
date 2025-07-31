"""Image preprocessing utilities for tracing preparation."""

from typing import Tuple, Optional
import numpy as np
from PIL import Image
import cv2


class ImagePreprocessor:
    """Handles image loading and preprocessing for vectorization."""
    
    def __init__(self):
        """Initialize image preprocessor."""
        pass
    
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