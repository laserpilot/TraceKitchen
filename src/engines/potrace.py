"""Potrace-based tracing engine for filled shapes and smooth curves."""

from typing import List, Dict, Any, Tuple
import numpy as np
try:
    import potrace
    POTRACE_AVAILABLE = True
except ImportError:
    POTRACE_AVAILABLE = False
import subprocess
import tempfile
import os
from pathlib import Path

from .base import TracingEngine


class PotraceEngine(TracingEngine):
    """Tracing engine using Potrace for smooth vector curves and filled shapes."""
    
    def __init__(self, **config):
        """Initialize Potrace engine."""
        super().__init__(**config)
        if not POTRACE_AVAILABLE:
            # Try to use system potrace binary as fallback
            self._check_system_potrace()
    
    def _check_system_potrace(self):
        """Check if system potrace binary is available."""
        try:
            result = subprocess.run(['potrace', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                self._use_system_binary = True
            else:
                self._use_system_binary = False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            self._use_system_binary = False
            
        if not self._use_system_binary:
            raise ImportError(
                "Potrace not available. Install pypotrace or system potrace binary."
            )
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            "turnpolicy": "minority",  # "black", "white", "left", "right", "minority", "majority"
            "turdsize": 2,  # Suppress speckles of up to this size
            "alphamax": 1.0,  # Corner threshold parameter
            "opticurve": True,  # Use curve optimization
            "opttolerance": 0.2,  # Curve optimization tolerance
            "blacklevel": 0.5,  # Threshold for black/white
            "invert": False,  # Invert bitmap before processing
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using Potrace.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of paths as coordinate sequences
        """
        # Get configuration with defaults
        config = {**self.get_default_config(), **self.config}
        
        # Preprocess image
        binary_image = self.preprocess_image(image)
        
        # Convert to bitmap format expected by potrace
        bitmap = self._prepare_bitmap(binary_image, config)
        
        if POTRACE_AVAILABLE:
            # Use pypotrace library
            paths = self._trace_with_pypotrace(bitmap, config)
        else:
            # Use system potrace binary
            paths = self._trace_with_system_potrace(bitmap, config)
        
        return paths
    
    def _prepare_bitmap(self, image: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Prepare bitmap for potrace processing.
        
        Args:
            image: Binary image
            config: Configuration parameters
            
        Returns:
            Bitmap ready for potrace
        """
        # Ensure binary
        binary = image > (255 * config["blacklevel"])
        
        # Invert if requested
        if config["invert"]:
            binary = ~binary
        
        return binary.astype(np.uint8)
    
    def _trace_with_pypotrace(self, bitmap: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Trace using pypotrace library.
        
        Args:
            bitmap: Binary bitmap
            config: Configuration parameters
            
        Returns:
            List of traced paths
        """
        # Create potrace bitmap
        bmp = potrace.Bitmap(bitmap)
        
        # Trace the bitmap
        path = bmp.trace(
            turdsize=config["turdsize"],
            turnpolicy=config["turnpolicy"], 
            alphamax=config["alphamax"],
            opticurve=config["opticurve"],
            opttolerance=config["opttolerance"]
        )
        
        # Convert potrace paths to our format
        paths = []
        for curve in path:
            path_points = []
            
            # Process each segment in the curve
            for segment in curve:
                if segment.is_corner:
                    # Corner point
                    path_points.append((float(segment.c.x), float(segment.c.y)))
                else:
                    # Bezier curve - sample points along curve
                    bezier_points = self._sample_bezier_curve(
                        segment.start_point, segment.c1, segment.c2, segment.end_point
                    )
                    path_points.extend(bezier_points)
            
            if len(path_points) >= 2:
                paths.append(path_points)
        
        return paths
    
    def _trace_with_system_potrace(self, bitmap: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Trace using system potrace binary.
        
        Args:
            bitmap: Binary bitmap  
            config: Configuration parameters
            
        Returns:
            List of traced paths
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save bitmap to temporary PBM file
            pbm_path = Path(tmpdir) / "input.pbm"
            svg_path = Path(tmpdir) / "output.svg"
            
            self._save_pbm(bitmap, pbm_path)
            
            # Build potrace command
            cmd = [
                'potrace',
                str(pbm_path),
                '--svg',
                '--output', str(svg_path),
                '--turnpolicy', config["turnpolicy"],
                '--turdsize', str(config["turdsize"]),
                '--alphamax', str(config["alphamax"]),
                '--opttolerance', str(config["opttolerance"])
            ]
            
            if not config["opticurve"]:
                cmd.append('--noopticurve')
            
            # Run potrace
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if result.returncode != 0:
                    raise RuntimeError(f"Potrace failed: {result.stderr}")
            except subprocess.TimeoutExpired:
                raise RuntimeError("Potrace process timed out")
            
            # Parse SVG output to extract paths
            if svg_path.exists():
                return self._parse_svg_paths(svg_path)
            else:
                return []
    
    def _save_pbm(self, bitmap: np.ndarray, filepath: Path):
        """Save bitmap as PBM file for potrace.
        
        Args:
            bitmap: Binary bitmap
            filepath: Output file path
        """
        height, width = bitmap.shape
        
        with open(filepath, 'wb') as f:
            # PBM header
            f.write(b'P4\n')
            f.write(f'{width} {height}\n'.encode())
            
            # Bitmap data (packed bits)
            for row in bitmap:
                # Pack 8 pixels per byte
                packed_row = []
                for i in range(0, width, 8):
                    byte = 0
                    for j in range(8):
                        if i + j < width and row[i + j]:
                            byte |= (1 << (7 - j))
                    packed_row.append(byte)
                f.write(bytes(packed_row))
    
    def _parse_svg_paths(self, svg_path: Path) -> List[List[Tuple[float, float]]]:
        """Parse SVG file to extract path coordinates.
        
        Args:
            svg_path: Path to SVG file
            
        Returns:
            List of coordinate paths
        """
        paths = []
        
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(svg_path)
            root = tree.getroot()
            
            # Find all path elements
            for path_elem in root.findall('.//{http://www.w3.org/2000/svg}path'):
                d_attr = path_elem.get('d', '')
                if d_attr:
                    path_coords = self._parse_svg_path_data(d_attr)
                    if path_coords:
                        paths.append(path_coords)
        
        except Exception as e:
            # If SVG parsing fails, return empty list
            print(f"Warning: Failed to parse SVG: {e}")
            return []
        
        return paths
    
    def _parse_svg_path_data(self, path_data: str) -> List[Tuple[float, float]]:
        """Parse SVG path data string into coordinates.
        
        Args:
            path_data: SVG path 'd' attribute string
            
        Returns:
            List of (x, y) coordinates
        """
        coords = []
        
        # Simple parser for basic SVG path commands
        # This is a simplified version - a full implementation would handle all SVG path commands
        import re
        
        # Extract M (moveto) and L (lineto) commands with coordinates
        commands = re.findall(r'[ML]\s*([0-9.-]+)\s+([0-9.-]+)', path_data)
        
        for cmd_match in commands:
            x, y = float(cmd_match[0]), float(cmd_match[1])
            coords.append((x, y))
        
        return coords
    
    def _sample_bezier_curve(self, p0, p1, p2, p3, num_points: int = 10) -> List[Tuple[float, float]]:
        """Sample points along a cubic Bezier curve.
        
        Args:
            p0, p1, p2, p3: Control points of the Bezier curve
            num_points: Number of points to sample
            
        Returns:
            List of sampled points
        """
        points = []
        
        for i in range(num_points + 1):
            t = i / num_points
            
            # Cubic Bezier formula: B(t) = (1-t)³P₀ + 3(1-t)²tP₁ + 3(1-t)t²P₂ + t³P₃
            x = (1-t)**3 * p0.x + 3*(1-t)**2*t * p1.x + 3*(1-t)*t**2 * p2.x + t**3 * p3.x
            y = (1-t)**3 * p0.y + 3*(1-t)**2*t * p1.y + 3*(1-t)*t**2 * p2.y + t**3 * p3.y
            
            points.append((float(x), float(y)))
        
        return points
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine."""
        backend = "pypotrace" if POTRACE_AVAILABLE else "system binary"
        return {
            "name": self.__class__.__name__,
            "description": f"Potrace-based tracing for smooth curves and filled shapes (using {backend})",
            "version": "1.0.0"
        }