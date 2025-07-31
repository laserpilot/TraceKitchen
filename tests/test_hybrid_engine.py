"""Tests for the hybrid tracing engine."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from engines.hybrid import HybridEngine


class TestHybridEngine(unittest.TestCase):
    """Test cases for HybridEngine."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = HybridEngine()
    
    def test_initialization(self):
        """Test that hybrid engine initializes with available engines."""
        self.assertIsInstance(self.engine.available_engines, dict)
        self.assertIn('centerline', self.engine.available_engines)
        self.assertIn('contour', self.engine.available_engines)
    
    def test_default_config(self):
        """Test default configuration includes hybrid-specific options."""
        config = self.engine.get_default_config()
        
        # Check hybrid-specific keys
        required_keys = ['selection_mode', 'quality_threshold', 'enable_fallback']
        for key in required_keys:
            self.assertIn(key, config)
        
        # Check valid selection modes
        self.assertIn(config['selection_mode'], ['auto', 'best_quality', 'fastest', 'compare_all'])
    
    def test_engine_info(self):
        """Test engine info includes hybrid description."""
        info = self.engine.get_engine_info()
        
        self.assertEqual(info['name'], 'HybridEngine')
        self.assertIn('hybrid', info['description'].lower())
        self.assertIn('automatic', info['description'].lower())
    
    def test_simple_image_tracing(self):
        """Test tracing with automatic engine selection."""
        # Create simple line image
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        paths = self.engine.trace(image)
        
        # Should successfully trace with some engine
        self.assertIsInstance(paths, list)
        # May or may not find paths depending on engine selection
    
    def test_selection_modes(self):
        """Test different selection modes."""
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        modes = ['auto', 'best_quality', 'fastest']
        
        for mode in modes:
            with self.subTest(mode=mode):
                engine = HybridEngine(selection_mode=mode)
                paths = engine.trace(image)
                self.assertIsInstance(paths, list)
    
    def test_compare_all_mode(self):
        """Test compare_all selection mode."""
        engine = HybridEngine(selection_mode='compare_all')
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        paths = engine.trace(image)
        self.assertIsInstance(paths, list)
    
    def test_engine_creation(self):
        """Test internal engine creation."""
        # Test creating centerline engine
        centerline_engine = self.engine._create_engine('centerline', {})
        self.assertIsNotNone(centerline_engine)
        
        # Test creating contour engine
        contour_engine = self.engine._create_engine('contour', {})
        self.assertIsNotNone(contour_engine)
        
        # Test invalid engine
        with self.assertRaises(ValueError):
            self.engine._create_engine('nonexistent', {})
    
    def test_suggest_best_engine(self):
        """Test engine suggestion functionality."""
        # Test with line art
        line_image = np.zeros((100, 200), dtype=np.uint8)
        line_image[45:55, 20:180] = 255  # Thin horizontal line
        
        suggestion = self.engine.suggest_best_engine(line_image)
        
        # Check result structure
        self.assertIn('recommended_engine', suggestion)
        self.assertIn('image_type', suggestion)
        self.assertIn('reasoning', suggestion)
        self.assertIn('alternatives', suggestion)
        self.assertIn('image_stats', suggestion)
        
        # Should suggest a valid engine
        self.assertIsInstance(suggestion['recommended_engine'], str)
        self.assertIn('Engine', suggestion['recommended_engine'])
    
    def test_compare_all_engines(self):
        """Test full engine comparison functionality."""
        image = np.zeros((100, 100), dtype=np.uint8)
        image[30:70, 30:70] = 255  # Filled square
        
        comparison = self.engine.compare_all_engines(image)
        
        # Check result structure
        self.assertIn('engine_metrics', comparison)
        self.assertIn('image_analysis', comparison)
        self.assertIn('report', comparison)
        self.assertIn('available_engines', comparison)
        
        # Should have analyzed available engines
        self.assertIsInstance(comparison['engine_metrics'], dict)
        self.assertIsInstance(comparison['report'], str)
        self.assertGreater(len(comparison['available_engines']), 0)
    
    def test_quality_threshold(self):
        """Test quality threshold functionality."""
        # High threshold should be more selective
        engine_high = HybridEngine(quality_threshold=0.9)
        
        # Low threshold should be more permissive
        engine_low = HybridEngine(quality_threshold=0.1)
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        # Both should work (though may select different engines)
        paths_high = engine_high.trace(image)
        paths_low = engine_low.trace(image)
        
        self.assertIsInstance(paths_high, list)
        self.assertIsInstance(paths_low, list)
    
    def test_fallback_behavior(self):
        """Test fallback to centerline engine."""
        # Enable fallback
        engine_fallback = HybridEngine(enable_fallback=True)
        
        # Disable fallback
        engine_no_fallback = HybridEngine(enable_fallback=False)
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        # With fallback should always return something
        paths_fallback = engine_fallback.trace(image)
        self.assertIsInstance(paths_fallback, list)
        
        # Without fallback may return empty list if all engines fail
        paths_no_fallback = engine_no_fallback.trace(image)
        self.assertIsInstance(paths_no_fallback, list)
    
    def test_custom_engine_configs(self):
        """Test passing configuration to sub-engines."""
        custom_config = {
            'centerline_config': {
                'smoothing_sigma': 2.0,
                'min_path_length': 5
            },
            'contour_config': {
                'min_contour_area': 100
            }
        }
        
        engine = HybridEngine(**custom_config)
        
        image = np.zeros((50, 100), dtype=np.uint8)
        image[20:30, 10:90] = 255
        
        paths = engine.trace(image)
        self.assertIsInstance(paths, list)
    
    def test_empty_image_handling(self):
        """Test handling of empty images."""
        empty_image = np.zeros((50, 50), dtype=np.uint8)
        
        paths = self.engine.trace(empty_image)
        
        # Should handle empty image gracefully
        self.assertIsInstance(paths, list)
        # May be empty list depending on engines
    
    def test_selection_score_calculation(self):
        """Test internal selection score calculation."""
        # Create mock metrics
        class MockMetrics:
            def __init__(self):
                self.num_paths = 5
                self.smoothness_score = 0.8
                self.efficiency_score = 2.0
                self.coverage_ratio = 0.6
                self.processing_time = 0.1
        
        metrics = MockMetrics()
        config = self.engine.get_default_config()
        
        score = self.engine._calculate_selection_score(metrics, config)
        
        # Should return a numeric score
        self.assertIsInstance(score, (int, float))
        self.assertGreaterEqual(score, 0)
    
    def test_different_image_types(self):
        """Test hybrid engine with different types of images."""
        # Line art
        line_image = np.zeros((100, 200), dtype=np.uint8)
        line_image[45:55, 20:180] = 255
        
        # Filled shapes
        shape_image = np.zeros((100, 100), dtype=np.uint8)
        shape_image[20:80, 20:80] = 255
        
        # Mixed content
        mixed_image = np.zeros((150, 150), dtype=np.uint8)
        mixed_image[20:30, 20:120] = 255  # Line
        mixed_image[50:100, 50:100] = 255  # Shape
        
        images = [line_image, shape_image, mixed_image]
        
        for i, image in enumerate(images):
            with self.subTest(image_type=i):
                paths = self.engine.trace(image)
                self.assertIsInstance(paths, list)


if __name__ == '__main__':
    unittest.main()