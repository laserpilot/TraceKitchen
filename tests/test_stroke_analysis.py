"""Tests for stroke weight analysis functionality."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from utils.stroke_analysis import StrokeAnalyzer


class TestStrokeAnalyzer(unittest.TestCase):
    """Test cases for StrokeAnalyzer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = StrokeAnalyzer()
    
    def test_distance_transform(self):
        """Test distance transform calculation."""
        # Create simple binary image with a thick line
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 20:80] = 255  # Thick horizontal line
        
        distance_map = self.analyzer._calculate_distance_transform(image)
        
        # Check that distance map has correct shape
        self.assertEqual(distance_map.shape, image.shape)
        
        # Check that center of line has maximum distance
        center_y, center_x = 25, 50
        center_distance = distance_map[center_y, center_x]
        self.assertGreater(center_distance, 3.0)  # Should be about 5 (half width)
    
    def test_path_thickness_measurement(self):
        """Test thickness measurement along a path."""
        # Create distance map
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 20:80] = 255
        distance_map = self.analyzer._calculate_distance_transform(image)
        
        # Create path through center of thick line
        path = [(x, 25.0) for x in range(25, 75, 5)]  # Path through center
        
        thickness = self.analyzer._measure_path_thickness(path, distance_map)
        
        # Should measure approximately the line width (10 pixels)
        self.assertGreater(thickness, 5.0)
        self.assertLess(thickness, 15.0)
    
    def test_empty_analysis(self):
        """Test analysis with empty input."""
        image = np.zeros((50, 50), dtype=np.uint8)
        paths = []
        
        result = self.analyzer.analyze_stroke_weights(image, paths)
        
        self.assertEqual(result["statistics"]["num_groups"], 0)
        self.assertEqual(result["statistics"]["total_paths"], 0)
        self.assertEqual(len(result["grouped_paths"]), 0)
    
    def test_single_path_analysis(self):
        """Test analysis with single path."""
        # Create image with single line
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 20:80] = 255
        
        # Single path
        paths = [[(x, 25.0) for x in range(25, 75, 5)]]
        
        result = self.analyzer.analyze_stroke_weights(image, paths)
        
        self.assertEqual(result["statistics"]["total_paths"], 1)
        self.assertGreater(len(result["grouped_paths"]), 0)
        self.assertIn(0, result["thickness_map"])
    
    def test_kmeans_clustering(self):
        """Test K-means clustering with different thickness paths."""
        # Create image with two different thickness lines
        image = np.zeros((100, 100), dtype=np.uint8)
        image[20:25, 20:80] = 255  # Thin line (5px thick)
        image[40:50, 20:80] = 255  # Thick line (10px thick)
        
        # Paths through each line
        paths = [
            [(x, 22.5) for x in range(25, 75, 5)],  # Through thin line
            [(x, 45.0) for x in range(25, 75, 5)]   # Through thick line
        ]
        
        result = self.analyzer.analyze_stroke_weights(
            image, paths, clustering_method="kmeans")
        
        # Should create at least 1 group, possibly 2 if thicknesses are different enough
        self.assertGreaterEqual(result["statistics"]["num_groups"], 1)
        self.assertEqual(result["statistics"]["total_paths"], 2)
    
    def test_threshold_clustering(self):
        """Test threshold-based clustering."""
        # Create image with varying thickness
        image = np.zeros((100, 150), dtype=np.uint8)
        image[20:25, 20:50] = 255   # Thin
        image[40:50, 50:100] = 255  # Medium
        image[60:75, 100:130] = 255 # Thick
        
        paths = [
            [(x, 22.5) for x in range(25, 45, 5)],   # Thin
            [(x, 45.0) for x in range(55, 95, 5)],   # Medium  
            [(x, 67.5) for x in range(105, 125, 5)]  # Thick
        ]
        
        result = self.analyzer.analyze_stroke_weights(
            image, paths, clustering_method="threshold")
        
        self.assertGreaterEqual(result["statistics"]["num_groups"], 1)
        self.assertEqual(result["statistics"]["total_paths"], 3)
    
    def test_pen_size_grouping(self):
        """Test grouping by predefined pen sizes."""
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 20:80] = 255
        
        paths = [[(x, 25.0) for x in range(25, 75, 5)]]
        pen_sizes = [0.3, 0.5, 0.7]  # mm
        
        result = self.analyzer.analyze_stroke_weights(
            image, paths, pen_sizes=pen_sizes)
        
        # Should assign to one of the pen sizes
        self.assertEqual(result["statistics"]["total_paths"], 1)
        self.assertIn("pen_", str(list(result["grouped_paths"].keys())[0]))
    
    def test_suggest_pen_sizes(self):
        """Test pen size suggestions."""
        # Test with various thickness ranges
        thin_thicknesses = [2.0, 2.5, 3.0]
        suggestions = self.analyzer.suggest_pen_sizes(thin_thicknesses)
        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)
        
        # Test with wide range
        wide_thicknesses = [1.0, 3.0, 5.0, 8.0]
        suggestions = self.analyzer.suggest_pen_sizes(wide_thicknesses)
        self.assertGreaterEqual(len(suggestions), 2)
    
    def test_statistics_calculation(self):
        """Test statistics calculation."""
        groups = {
            "thin": [[(0, 0), (10, 0)], [(0, 5), (10, 5)]],
            "thick": [[(0, 10), (20, 10)]]
        }
        thicknesses = [2.0, 2.5, 8.0]
        
        stats = self.analyzer._calculate_statistics(groups, thicknesses)
        
        self.assertEqual(stats["num_groups"], 2)
        self.assertEqual(stats["total_paths"], 3)
        self.assertIn("thickness_stats", stats)
        self.assertEqual(stats["thickness_stats"]["min"], 2.0)
        self.assertEqual(stats["thickness_stats"]["max"], 8.0)
        self.assertIn("group_stats", stats)


if __name__ == '__main__':
    unittest.main()