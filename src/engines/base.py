"""Abstract base class for tracing engines."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import numpy as np


class TracingEngine(ABC):
    """Abstract base class for image vectorization engines."""
    
    def __init__(self, **config):
        """Initialize the tracing engine with configuration parameters.
        
        Args:
            **config: Engine-specific configuration parameters
        """
        self.config = config
    
    @abstractmethod
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace an image and return vector paths.
        
        Args:
            image: Input image as numpy array (binary: 0=background, 255=foreground)
            
        Returns:
            List of paths, where each path is a list of (x, y) coordinate tuples
        """
        pass
    
    @abstractmethod
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters for this engine.
        
        Returns:
            Dictionary of parameter names and default values
        """
        pass
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image before tracing (can be overridden by subclasses).
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image ready for tracing
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            # Convert RGB to grayscale using standard weights
            image = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
        
        # Ensure binary image (0 or 255)
        return np.where(image > 127, 255, 0).astype(np.uint8)
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine.
        
        Returns:
            Dictionary with engine name, description, and version
        """
        return {
            "name": self.__class__.__name__,
            "description": self.__doc__ or "No description available",
            "version": "1.0.0"
        }