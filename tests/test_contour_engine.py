"""Tests for the contour-based tracing engine."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from engines.contour import ContourEngine


class TestContourEngine(unittest.TestCase):
    """Test cases for ContourEngine."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = ContourEngine()
    
    def test_default_config(self):
        """Test that default configuration is valid."""
        config = self.engine.get_default_config()
        
        # Check required keys exist
        required_keys = ['contour_mode', 'contour_method', 'min_contour_area']
        for key in required_keys:
            self.assertIn(key, config)
        
        # Check valid values
        self.assertIn(config['contour_mode'], ['external', 'list', 'ccomp', 'tree'])
        self.assertIn(config['contour_method'], ['none', 'simple', 'tc89_l1', 'tc89_kcos'])
        self.assertIsInstance(config['min_contour_area'], (int, float))
    
    def test_engine_info(self):
        """Test engine info retrieval."""
        info = self.engine.get_engine_info()
        
        self.assertIn('name', info)
        self.assertIn('description', info)
        self.assertIn('version', info)
        self.assertEqual(info['name'], 'ContourEngine')
        self.assertIn('contour', info['description'].lower())
    
    def test_simple_shape_tracing(self):
        """Test tracing a simple filled rectangle."""
        # Create simple filled rectangle
        image = np.zeros((100, 100), dtype=np.uint8)
        image[30:70, 20:80] = 255  # Filled rectangle
        
        paths = self.engine.trace(image)
        
        # Should find at least one contour
        self.assertGreater(len(paths), 0)
        
        # Check that main path has reasonable number of points
        if paths:
            main_path = max(paths, key=len)
            self.assertGreaterEqual(len(main_path), 4)  # At least a rectangle outline
    
    def test_multiple_shapes(self):
        """Test tracing multiple separate shapes."""
        image = np.zeros((150, 150), dtype=np.uint8)
        
        # Two separate rectangles
        image[20:50, 20:50] = 255
        image[80:110, 80:110] = 255
        
        paths = self.engine.trace(image)
        
        # Should find multiple contours
        self.assertGreaterEqual(len(paths), 2)
    
    def test_empty_image(self):
        """Test tracing an empty image."""
        image = np.zeros((50, 50), dtype=np.uint8)
        
        paths = self.engine.trace(image)
        
        # Should return empty list for empty image
        self.assertEqual(len(paths), 0)
    
    def test_morphology_operations(self):
        """Test morphological operations configuration."""
        # Test with morphology disabled
        engine_no_morph = ContourEngine(
            apply_closing=False,
            apply_opening=False,
            morphology_kernel_size=0
        )
        
        image = np.zeros((50, 50), dtype=np.uint8)
        image[20:30, 20:30] = 255
        
        paths = engine_no_morph.trace(image)
        self.assertIsInstance(paths, list)
    
    def test_contour_modes(self):
        """Test different contour detection modes."""
        image = np.zeros((100, 100), dtype=np.uint8)
        # Create nested rectangles
        image[20:80, 20:80] = 255
        image[40:60, 40:60] = 0  # Hole in the middle
        
        # Test external mode (should find outer contour only)
        engine_external = ContourEngine(contour_mode="external")
        paths_external = engine_external.trace(image)
        
        # Test list mode (should find all contours)
        engine_list = ContourEngine(contour_mode="list")
        paths_list = engine_list.trace(image)
        
        # Both should work
        self.assertIsInstance(paths_external, list)
        self.assertIsInstance(paths_list, list)
    
    def test_area_filtering(self):
        """Test minimum area filtering."""
        image = np.zeros((100, 100), dtype=np.uint8)
        
        # Large shape
        image[20:80, 20:80] = 255
        
        # Small noise
        image[5:8, 5:8] = 255
        
        # Test with high minimum area
        engine_filtered = ContourEngine(min_contour_area=100)
        paths_filtered = engine_filtered.trace(image)
        
        # Test with low minimum area
        engine_unfiltered = ContourEngine(min_contour_area=1)
        paths_unfiltered = engine_unfiltered.trace(image)
        
        # Filtered should have fewer paths
        self.assertLessEqual(len(paths_filtered), len(paths_unfiltered))
    
    def test_path_simplification(self):
        """Test Douglas-Peucker path simplification."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[30:70, 30:70] = 255
        
        # Test with no simplification
        engine_no_simp = ContourEngine(douglas_peucker_epsilon=0)
        paths_no_simp = engine_no_simp.trace(image)
        
        # Test with simplification
        engine_simp = ContourEngine(douglas_peucker_epsilon=5.0)
        paths_simp = engine_simp.trace(image)
        
        # Simplified paths should generally have fewer points
        if paths_no_simp and paths_simp:
            total_points_no_simp = sum(len(path) for path in paths_no_simp)
            total_points_simp = sum(len(path) for path in paths_simp)
            self.assertLessEqual(total_points_simp, total_points_no_simp)
    
    def test_point_distance_calculation(self):
        """Test point distance calculation helper."""
        p1 = (0.0, 0.0)
        p2 = (3.0, 4.0)
        
        distance = self.engine._point_distance(p1, p2)
        self.assertAlmostEqual(distance, 5.0, places=2)  # 3-4-5 triangle
    
    def test_path_area_calculation(self):
        """Test path area calculation using shoelace formula."""
        # Square path
        square_path = [(0, 0), (10, 0), (10, 10), (0, 10)]
        area = self.engine._calculate_path_area(square_path)
        self.assertAlmostEqual(area, 100.0, places=1)
        
        # Triangle path
        triangle_path = [(0, 0), (10, 0), (5, 10)]
        area = self.engine._calculate_path_area(triangle_path)
        self.assertAlmostEqual(area, 50.0, places=1)
    
    def test_custom_configuration(self):
        """Test engine with custom configuration."""
        custom_config = {
            'contour_mode': 'list',
            'smoothing_sigma': 2.0,
            'min_contour_area': 200,
            'apply_closing': True
        }
        
        engine = ContourEngine(**custom_config)
        
        # Create test image
        image = np.zeros((100, 100), dtype=np.uint8)
        image[30:70, 30:70] = 255
        
        paths = engine.trace(image)
        
        # Should work with custom config
        self.assertIsInstance(paths, list)


if __name__ == '__main__':
    unittest.main()