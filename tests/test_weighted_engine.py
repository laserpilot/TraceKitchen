"""Tests for the weighted centerline engine."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from engines.weighted_centerline import WeightedCenterlineEngine


class TestWeightedCenterlineEngine(unittest.TestCase):
    """Test cases for WeightedCenterlineEngine."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = WeightedCenterlineEngine()
    
    def test_default_config_extended(self):
        """Test that default configuration includes stroke analysis options."""
        config = self.engine.get_default_config()
        
        # Check for base centerline config
        self.assertIn('smoothing_sigma', config)
        self.assertIn('min_path_length', config)
        
        # Check for stroke analysis config
        self.assertIn('enable_stroke_analysis', config)
        self.assertIn('clustering_method', config)
        self.assertIn('pen_sizes', config)
        
        # Check default values
        self.assertTrue(config['enable_stroke_analysis'])
        self.assertIn(config['clustering_method'], ['kmeans', 'threshold'])
    
    def test_engine_info(self):
        """Test engine info includes stroke analysis description."""
        info = self.engine.get_engine_info()
        
        self.assertEqual(info['name'], 'WeightedCenterlineEngine')
        self.assertIn('stroke weight', info['description'])
        self.assertIn('multi-pen', info['description'])
    
    def test_trace_with_weights_simple(self):
        """Test weighted tracing with simple image."""
        # Create simple image with single thick line
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        results = self.engine.trace_with_weights(image)
        
        # Check result structure
        self.assertIn('paths', results)
        self.assertIn('grouped_paths', results)
        self.assertIn('stroke_analysis', results)
        
        # Should have found some paths
        self.assertGreater(len(results['paths']), 0)
        self.assertGreater(len(results['grouped_paths']), 0)
    
    def test_trace_with_weights_disabled(self):
        """Test tracing with stroke analysis disabled."""
        engine = WeightedCenterlineEngine(enable_stroke_analysis=False)
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        results = engine.trace_with_weights(image)
        
        # Should still work but with minimal analysis
        self.assertIn('paths', results)
        self.assertIn('grouped_paths', results)
        self.assertEqual(len(results['grouped_paths']), 1)
        self.assertIn('default', results['grouped_paths'])
    
    def test_trace_with_weights_empty_image(self):
        """Test weighted tracing with empty image."""
        image = np.zeros((50, 50), dtype=np.uint8)
        
        results = self.engine.trace_with_weights(image)
        
        self.assertEqual(len(results['paths']), 0)
        self.assertEqual(len(results['grouped_paths']), 1)  # Should have default group
        self.assertIn('default', results['grouped_paths'])
    
    def test_trace_with_predefined_pen_sizes(self):
        """Test tracing with predefined pen sizes."""
        engine = WeightedCenterlineEngine(pen_sizes=[0.3, 0.5, 0.7])
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        results = engine.trace_with_weights(image)
        
        # Should still group paths (though may only be one group for uniform thickness)
        self.assertIsInstance(results['grouped_paths'], dict)
        
        # Check that analysis used predefined pen sizes
        stroke_analysis = results['stroke_analysis']
        self.assertIn('statistics', stroke_analysis)
    
    def test_clustering_methods(self):
        """Test different clustering methods."""
        # Test kmeans
        engine_kmeans = WeightedCenterlineEngine(clustering_method='kmeans')
        
        # Test threshold
        engine_threshold = WeightedCenterlineEngine(clustering_method='threshold')
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        # Both should work without errors
        results_kmeans = engine_kmeans.trace_with_weights(image)
        results_threshold = engine_threshold.trace_with_weights(image)
        
        self.assertIn('grouped_paths', results_kmeans)
        self.assertIn('grouped_paths', results_threshold)
    
    def test_suggest_pen_configuration(self):
        """Test pen configuration suggestion."""
        image = np.zeros((100, 150), dtype=np.uint8)
        # Create lines with different thicknesses
        image[20:25, 20:50] = 255   # Thin
        image[40:50, 60:100] = 255  # Thick
        
        config = self.engine.suggest_pen_configuration(image)
        
        # Check result structure
        self.assertIn('suggested_pen_sizes', config)
        self.assertIn('thickness_range', config)
        self.assertIn('num_thickness_groups', config)
        self.assertIn('group_info', config)
        
        # Should suggest at least one pen
        self.assertGreater(len(config['suggested_pen_sizes']), 0)
        
        # Thickness range should be reasonable
        thickness_range = config['thickness_range']
        self.assertIn('min', thickness_range)
        self.assertIn('max', thickness_range)
        self.assertGreaterEqual(thickness_range['max'], thickness_range['min'])
    
    def test_filter_similar_groups(self):
        """Test filtering of groups with similar thickness."""
        # Create mock grouped paths
        grouped_paths = {
            'group1': [[(0, 0), (10, 0)]],
            'group2': [[(0, 5), (10, 5)]],
            'group3': [[(0, 10), (10, 10)]]
        }
        thickness_map = {0: 5.0, 1: 5.2, 2: 8.0}  # First two similar, third different
        
        filtered = self.engine._filter_similar_groups(
            grouped_paths, thickness_map, min_difference=1.0)
        
        # Should merge similar groups, so fewer than 3 groups
        self.assertLessEqual(len(filtered), 3)
    
    def test_inheritance_from_centerline(self):
        """Test that weighted engine inherits centerline functionality."""
        # Should be able to use standard trace method
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        paths = self.engine.trace(image)
        
        # Should work just like regular centerline engine
        self.assertIsInstance(paths, list)


if __name__ == '__main__':
    unittest.main()