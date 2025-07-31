"""Tests for the centerline tracing engine."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from engines.centerline import CenterlineEngine


class TestCenterlineEngine(unittest.TestCase):
    """Test cases for CenterlineEngine."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = CenterlineEngine()
    
    def test_default_config(self):
        """Test that default configuration is valid."""
        config = self.engine.get_default_config()
        
        # Check required keys exist
        required_keys = ['smoothing_sigma', 'min_path_length', 'douglas_peucker_epsilon']
        for key in required_keys:
            self.assertIn(key, config)
        
        # Check value types
        self.assertIsInstance(config['smoothing_sigma'], (int, float))
        self.assertIsInstance(config['min_path_length'], int)
        self.assertIsInstance(config['douglas_peucker_epsilon'], (int, float))
    
    def test_engine_info(self):
        """Test engine info retrieval."""
        info = self.engine.get_engine_info()
        
        self.assertIn('name', info)
        self.assertIn('description', info)
        self.assertIn('version', info)
        self.assertEqual(info['name'], 'CenterlineEngine')
    
    def test_simple_line_tracing(self):
        """Test tracing a simple horizontal line."""
        # Create simple horizontal line image
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255  # Thick horizontal line
        
        paths = self.engine.trace(image)
        
        # Should find at least one path
        self.assertGreater(len(paths), 0)
        
        # Check that path has reasonable number of points
        if paths:
            self.assertGreaterEqual(len(paths[0]), 2)
    
    def test_empty_image(self):
        """Test tracing an empty image."""
        image = np.zeros((50, 50), dtype=np.uint8)
        
        paths = self.engine.trace(image)
        
        # Should return empty list for empty image
        self.assertEqual(len(paths), 0)
    
    def test_single_pixel_line(self):
        """Test tracing a single-pixel line."""
        image = np.zeros((50, 50), dtype=np.uint8)
        
        # Draw diagonal line
        for i in range(10, 40):
            image[i, i] = 255
        
        paths = self.engine.trace(image)
        
        # Should find at least one path
        self.assertGreater(len(paths), 0)
    
    def test_custom_config(self):
        """Test engine with custom configuration."""
        custom_config = {
            'smoothing_sigma': 1.5,
            'min_path_length': 5,
            'douglas_peucker_epsilon': 2.0
        }
        
        engine = CenterlineEngine(**custom_config)
        
        # Create test image
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        paths = engine.trace(image)
        
        # Should work with custom config
        self.assertIsInstance(paths, list)


if __name__ == '__main__':
    unittest.main()