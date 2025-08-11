"""Autotrace-based tracing engine for centerline and outline vectorization."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import subprocess
import tempfile
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import warnings
import shutil

from .base import TracingEngine


class AutotraceEngine(TracingEngine):
    """Tracing engine using Autotrace for centerline and outline vectorization."""
    
    def __init__(self, **config):
        """Initialize Autotrace engine."""
        super().__init__(**config)
        self._check_autotrace_availability()
    
    def _check_autotrace_availability(self):
        """Check if autotrace binary is available."""
        self.autotrace_available = shutil.which('autotrace') is not None
        
        if not self.autotrace_available:
            warnings.warn(
                "Autotrace binary not found. Install autotrace or add to PATH.\n"
                "Ubuntu/Debian: sudo apt-get install autotrace\n"
                "macOS: brew install autotrace\n"
                "Windows: Download from http://autotrace.sourceforge.net/"
            )
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            # Tracing mode
            "centerline": True,              # Use centerline tracing instead of outline
            "output_format": "svg",          # Output format
            
            # Error and fitting parameters
            "error_threshold": 2.0,          # Curve fitting error threshold
            "filter_iterations": 4,          # Number of filter iterations
            "line_threshold": 1.0,           # Line detection threshold
            "line_reversion_threshold": 0.01, # Line reversion threshold
            
            # Corner detection
            "corner_threshold": 100.0,       # Corner detection threshold (degrees)
            "corner_surround": 4,            # Corner surround distance
            "corner_always_threshold": 60.0, # Always detect corners at this angle
            
            # Preprocessing
            "despeckle_level": 0,            # Despeckle level (0=none, higher=more aggressive)
            "despeckle_tightness": 2.0,      # Despeckle tightness
            "noise_removal": 0.99,           # Noise removal threshold
            
            # Advanced options
            "tangent_surround": 3,           # Tangent surround distance
            "remove_adjacent_corners": False, # Remove adjacent corners
            "preserve_width": False,         # Preserve line width information
            
            # Performance
            "background_color": "ffffff",    # Background color (hex)
            "log_file": None,                # Log file path (None = no logging)
        }
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get information about this engine."""
        return {
            "name": "Autotrace Engine",
            "version": "1.0.0",
            "description": "Professional centerline and outline tracing using Autotrace",
            "capabilities": [
                "Centerline tracing",
                "Outline tracing", 
                "Advanced preprocessing",
                "Configurable curve fitting",
                "Noise removal and despeckling"
            ],
            "best_for": [
                "Technical drawings",
                "Line art with varying thickness",
                "Detailed illustrations",
                "Professional vectorization"
            ],
            "input_types": ["binary"],
            "output_types": ["paths"],
            "available": self.autotrace_available
        }
    
    def trace(self, binary_image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Trace binary image using Autotrace.
        
        Args:
            binary_image: Binary image (0=background, 255=foreground)
            
        Returns:
            List of paths, each path is a list of (x, y) coordinates
        """
        if not self.autotrace_available:
            raise RuntimeError("Autotrace not available. Please install autotrace binary.")
        
        # Get configuration by merging defaults with user config
        config = self.get_default_config()
        config.update(self.config)
        
        try:
            # Prepare input image
            input_path = self._save_bitmap_for_autotrace(binary_image)
            
            # Run autotrace
            svg_content = self._run_autotrace(input_path, config)
            
            # Parse SVG output to extract paths
            paths = self._parse_svg_paths(svg_content)
            
            # Clean up temporary file
            os.unlink(input_path)
            
            return paths
            
        except Exception as e:
            raise RuntimeError(f"Autotrace processing failed: {str(e)}")
    
    def _save_bitmap_for_autotrace(self, bitmap: np.ndarray) -> str:
        """
        Save bitmap as PBM file for autotrace input.
        
        Args:
            bitmap: Binary numpy array
            
        Returns:
            Path to temporary PBM file
        """
        # Ensure binary format (autotrace expects 0/1 values)
        binary = (bitmap > 127).astype(np.uint8)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pbm', delete=False) as f:
            temp_path = f.name
            
            # Write PBM header
            height, width = binary.shape
            f.write(f"P1\n{width} {height}\n")
            
            # Write pixel data
            for row in binary:
                f.write(' '.join(map(str, row)) + '\n')
        
        return temp_path
    
    def _run_autotrace(self, input_path: str, config: Dict[str, Any]) -> str:
        """
        Run autotrace binary with specified configuration.
        
        Args:
            input_path: Path to input PBM file
            config: Autotrace configuration parameters
            
        Returns:
            SVG content as string
        """
        # Build autotrace command
        cmd = ['autotrace']
        
        # Output format
        cmd.extend(['--output-format', config.get('output_format', 'svg')])
        
        # Centerline vs outline mode
        if config.get('centerline', True):
            cmd.append('--centerline')
        
        # Error and fitting parameters
        if 'error_threshold' in config:
            cmd.extend(['--error-threshold', str(config['error_threshold'])])
        
        if 'filter_iterations' in config:
            cmd.extend(['--filter-iterations', str(config['filter_iterations'])])
        
        if 'line_threshold' in config:
            cmd.extend(['--line-threshold', str(config['line_threshold'])])
        
        if 'line_reversion_threshold' in config:
            cmd.extend(['--line-reversion-threshold', str(config['line_reversion_threshold'])])
        
        # Corner detection parameters
        if 'corner_threshold' in config:
            cmd.extend(['--corner-threshold', str(config['corner_threshold'])])
        
        if 'corner_surround' in config:
            cmd.extend(['--corner-surround', str(config['corner_surround'])])
        
        if 'corner_always_threshold' in config:
            cmd.extend(['--corner-always-threshold', str(config['corner_always_threshold'])])
        
        # Preprocessing parameters
        if config.get('despeckle_level', 0) > 0:
            cmd.extend(['--despeckle-level', str(config['despeckle_level'])])
        
        if 'despeckle_tightness' in config:
            cmd.extend(['--despeckle-tightness', str(config['despeckle_tightness'])])
        
        if 'noise_removal' in config:
            cmd.extend(['--noise-removal', str(config['noise_removal'])])
        
        # Advanced options
        if 'tangent_surround' in config:
            cmd.extend(['--tangent-surround', str(config['tangent_surround'])])
        
        if config.get('remove_adjacent_corners', False):
            cmd.append('--remove-adjacent-corners')
        
        if config.get('preserve_width', False):
            cmd.append('--preserve-width')
        
        # Background color
        if 'background_color' in config:
            cmd.extend(['--background-color', config['background_color']])
        
        # Log file
        if config.get('log_file'):
            cmd.extend(['--log', config['log_file']])
        
        # Input file
        cmd.append(input_path)
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as f:
            output_path = f.name
        
        cmd.extend(['--output-file', output_path])
        
        try:
            # Run autotrace
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                raise RuntimeError(f"Autotrace failed with return code {result.returncode}: {result.stderr}")
            
            # Read SVG output
            with open(output_path, 'r', encoding='utf-8') as f:
                svg_content = f.read()
            
            # Clean up
            os.unlink(output_path)
            
            return svg_content
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("Autotrace timed out (60 seconds)")
        except Exception as e:
            # Clean up on error
            try:
                os.unlink(output_path)
            except:
                pass
            raise e
    
    def _parse_svg_paths(self, svg_content: str) -> List[List[Tuple[float, float]]]:
        """
        Parse SVG content to extract path coordinates.
        
        Args:
            svg_content: SVG XML content
            
        Returns:
            List of paths as coordinate lists
        """
        try:
            # Parse SVG XML
            root = ET.fromstring(svg_content)
            
            # Find all path elements (handle namespaces)
            namespaces = {'svg': 'http://www.w3.org/2000/svg'}
            paths = []
            
            # Try different path element queries
            path_elements = (
                root.findall('.//svg:path', namespaces) or 
                root.findall('.//path') or
                root.findall('.//*[@d]')  # Any element with 'd' attribute
            )
            
            for path_elem in path_elements:
                d_attr = path_elem.get('d')
                if d_attr:
                    path_coords = self._parse_path_d(d_attr)
                    if path_coords and len(path_coords) >= 2:
                        paths.append(path_coords)
            
            return paths
            
        except ET.ParseError as e:
            warnings.warn(f"Failed to parse SVG: {e}")
            return []
        except Exception as e:
            warnings.warn(f"Error parsing SVG paths: {e}")
            return []
    
    def _parse_path_d(self, d_attr: str) -> List[Tuple[float, float]]:
        """
        Parse SVG path 'd' attribute to extract coordinates.
        
        Args:
            d_attr: SVG path 'd' attribute string
            
        Returns:
            List of (x, y) coordinates
        """
        import re
        
        coords = []
        
        try:
            # Simple parser for basic path commands (M, L, C, Z)
            # This is a simplified version - production code might use a proper SVG path parser
            
            # Remove extra whitespace and split by commands
            d_attr = re.sub(r'\s+', ' ', d_attr.strip())
            
            # Extract coordinate pairs using regex
            # Match floating point numbers (including negative)
            coord_pattern = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)'
            coords_raw = re.findall(coord_pattern, d_attr)
            
            # Convert to float pairs
            for i in range(0, len(coords_raw) - 1, 2):
                try:
                    x = float(coords_raw[i])
                    y = float(coords_raw[i + 1])
                    coords.append((x, y))
                except (ValueError, IndexError):
                    continue
            
            return coords
            
        except Exception as e:
            warnings.warn(f"Error parsing path coordinates: {e}")
            return []
    
    def analyze_performance(self, binary_image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze expected performance characteristics for this image.
        
        Args:
            binary_image: Input binary image
            
        Returns:
            Performance analysis
        """
        height, width = binary_image.shape
        total_pixels = height * width
        foreground_pixels = np.sum(binary_image > 127)
        
        # Estimate complexity based on image characteristics
        complexity_factor = (foreground_pixels / total_pixels) * (total_pixels / 1000000)
        
        # Autotrace is generally slower but more accurate
        estimated_time = complexity_factor * 3.0 + 2.0  # Base 2 seconds + complexity
        
        return {
            "estimated_processing_time": estimated_time,
            "complexity_factor": complexity_factor,
            "memory_usage": "medium",
            "accuracy": "high",
            "best_for_image": self._assess_image_suitability(binary_image)
        }
    
    def _assess_image_suitability(self, binary_image: np.ndarray) -> str:
        """Assess if this engine is suitable for the given image."""
        height, width = binary_image.shape
        total_pixels = height * width
        foreground_pixels = np.sum(binary_image > 127)
        foreground_ratio = foreground_pixels / total_pixels
        
        # Autotrace works well with various image types
        if foreground_ratio < 0.1:
            return "excellent_for_line_art"
        elif foreground_ratio < 0.3:
            return "good_for_technical_drawings"
        elif foreground_ratio < 0.6:
            return "suitable_for_illustrations"
        else:
            return "may_need_preprocessing"
    
    def get_parameter_info(self) -> Dict[str, Dict[str, Any]]:
        """Get detailed parameter information for UI generation."""
        return {
            "centerline": {
                "type": "boolean",
                "default": True,
                "description": "Use centerline tracing instead of outline",
                "tooltip": "Centerline tracing extracts the middle path of thick lines"
            },
            "error_threshold": {
                "type": "float",
                "default": 2.0,
                "min": 0.1,
                "max": 10.0,
                "step": 0.1,
                "description": "Curve fitting error threshold",
                "tooltip": "Lower values create more accurate but complex paths"
            },
            "corner_threshold": {
                "type": "float", 
                "default": 100.0,
                "min": 0.0,
                "max": 180.0,
                "step": 5.0,
                "description": "Corner detection angle threshold",
                "tooltip": "Angles sharper than this will be detected as corners"
            },
            "despeckle_level": {
                "type": "integer",
                "default": 0,
                "min": 0,
                "max": 20,
                "step": 1,
                "description": "Noise removal intensity",
                "tooltip": "Higher values remove more noise but may affect detail"
            },
            "filter_iterations": {
                "type": "integer",
                "default": 4,
                "min": 0,
                "max": 10,
                "step": 1,
                "description": "Number of smoothing iterations",
                "tooltip": "More iterations create smoother but less detailed results"
            }
        }