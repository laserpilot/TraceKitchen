"""Tests for engine comparison and quality metrics."""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from utils.engine_comparison import EngineComparator, EngineMetrics
from engines.centerline import CenterlineEngine
from engines.contour import ContourEngine


class TestEngineComparator(unittest.TestCase):
    """Test cases for EngineComparator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.comparator = EngineComparator()
        self.test_image = self._create_test_image()
    
    def _create_test_image(self):
        """Create a simple test image for comparison."""
        image = np.zeros((100, 150), dtype=np.uint8)
        image[30:70, 30:120] = 255  # Rectangle
        image[45:55, 20:130] = 255  # Horizontal line through rectangle
        return image
    
    def test_engine_metrics_dataclass(self):
        """Test EngineMetrics dataclass functionality."""
        metrics = EngineMetrics(
            engine_name="TestEngine",
            processing_time=0.1,
            num_paths=5,
            total_points=100,
            total_length=500.0,
            avg_path_length=100.0,
            path_complexity=0.2,
            bbox_area=1000.0,
            coverage_ratio=0.5,
            smoothness_score=0.8,
            efficiency_score=2.0
        )
        
        # Test to_dict method
        metrics_dict = metrics.to_dict()
        self.assertIsInstance(metrics_dict, dict)
        self.assertEqual(metrics_dict['engine_name'], "TestEngine")
        self.assertEqual(metrics_dict['num_paths'], 5)
    
    def test_evaluate_single_engine(self):
        """Test evaluation of a single engine."""
        engine = CenterlineEngine()
        
        metrics = self.comparator.evaluate_engine(engine, self.test_image)
        
        # Check metrics structure
        self.assertIsInstance(metrics, EngineMetrics)
        self.assertEqual(metrics.engine_name, "CenterlineEngine")
        self.assertGreaterEqual(metrics.processing_time, 0)
        self.assertGreaterEqual(metrics.num_paths, 0)
        self.assertGreaterEqual(metrics.total_points, 0)
        self.assertGreaterEqual(metrics.total_length, 0)
        self.assertGreaterEqual(metrics.bbox_area, 0)
        self.assertGreaterEqual(metrics.coverage_ratio, 0)
        self.assertLessEqual(metrics.coverage_ratio, 1)
    
    def test_evaluate_engine_empty_image(self):
        """Test evaluation with empty image."""
        engine = CenterlineEngine()
        empty_image = np.zeros((50, 50), dtype=np.uint8)
        
        metrics = self.comparator.evaluate_engine(engine, empty_image)
        
        # Should handle empty image gracefully
        self.assertEqual(metrics.num_paths, 0)
        self.assertEqual(metrics.total_points, 0)
        self.assertEqual(metrics.total_length, 0.0)
    
    def test_compare_multiple_engines(self):
        """Test comparison of multiple engines."""
        engines = [
            CenterlineEngine(),
            ContourEngine()
        ]
        
        results = self.comparator.compare_engines(engines, self.test_image)
        
        # Should return results for both engines
        self.assertIsInstance(results, dict)
        self.assertIn("CenterlineEngine", results)
        self.assertIn("ContourEngine", results)
        
        # Each result should be EngineMetrics
        for engine_name, metrics in results.items():
            self.assertIsInstance(metrics, EngineMetrics)
            self.assertEqual(metrics.engine_name, engine_name)
    
    def test_smoothness_score_calculation(self):
        """Test smoothness score calculation."""
        # Straight line (should be smooth)
        straight_path = [(0, 0), (10, 0), (20, 0), (30, 0)]
        straight_paths = [straight_path]
        
        # Zigzag line (should be less smooth)
        zigzag_path = [(0, 0), (10, 10), (20, 0), (30, 10)]
        zigzag_paths = [zigzag_path]
        
        straight_score = self.comparator._calculate_smoothness_score(straight_paths)
        zigzag_score = self.comparator._calculate_smoothness_score(zigzag_paths)
        
        # Straight line should be smoother
        self.assertGreater(straight_score, zigzag_score)
        
        # Both should be non-negative
        self.assertGreaterEqual(straight_score, 0)
        self.assertGreaterEqual(zigzag_score, 0)
    
    def test_analyze_image_characteristics(self):
        """Test image characteristic analysis."""
        analysis = self.comparator.analyze_image_characteristics(self.test_image)
        
        # Check analysis structure
        required_keys = ['total_pixels', 'foreground_pixels', 'foreground_ratio', 
                        'num_components', 'image_type', 'recommended_engines']
        for key in required_keys:
            self.assertIn(key, analysis)
        
        # Check value types and ranges
        self.assertIsInstance(analysis['total_pixels'], (int, np.integer))
        self.assertIsInstance(analysis['foreground_pixels'], (int, np.integer))
        self.assertIsInstance(analysis['foreground_ratio'], float)
        self.assertGreaterEqual(analysis['foreground_ratio'], 0)
        self.assertLessEqual(analysis['foreground_ratio'], 1)
        self.assertIsInstance(analysis['num_components'], int)
        self.assertIsInstance(analysis['image_type'], str)
        self.assertIsInstance(analysis['recommended_engines'], list)
    
    def test_image_type_classification(self):
        """Test image type classification."""
        # Line art image
        line_image = np.zeros((100, 200), dtype=np.uint8)
        line_image[45:55, 20:180] = 255  # Thin horizontal line
        
        line_analysis = self.comparator.analyze_image_characteristics(line_image)
        
        # Should classify appropriately
        self.assertIn(line_analysis['image_type'], 
                     ['line_art', 'sketch', 'mixed', 'shapes'])
        
        # Filled shape image
        shape_image = np.zeros((100, 100), dtype=np.uint8)
        shape_image[20:80, 20:80] = 255  # Large filled square
        
        shape_analysis = self.comparator.analyze_image_characteristics(shape_image)
        
        # Different image should potentially have different classification
        self.assertIsInstance(shape_analysis['image_type'], str)
    
    def test_engine_recommendations(self):
        """Test engine recommendation logic."""
        # Test various image types
        image_types = ['line_art', 'filled_shapes', 'sketch', 'shapes', 'mixed']
        
        for image_type in image_types:
            recommendations = self.comparator._recommend_engines(image_type, [])
            
            # Should recommend at least one engine
            self.assertGreater(len(recommendations), 0)
            
            # All recommendations should be valid engine names
            valid_engines = ['CenterlineEngine', 'ContourEngine', 'PotraceEngine']
            for rec in recommendations:
                self.assertIn(rec, valid_engines)
    
    def test_comparison_report_generation(self):
        """Test comparison report generation."""
        # Create mock results
        mock_metrics_1 = EngineMetrics(
            engine_name="Engine1",
            processing_time=0.1,
            num_paths=3,
            total_points=50,
            total_length=100.0,
            avg_path_length=33.3,
            path_complexity=0.5,
            bbox_area=500.0,
            coverage_ratio=0.3,
            smoothness_score=0.8,
            efficiency_score=0.5
        )
        
        mock_metrics_2 = EngineMetrics(
            engine_name="Engine2",
            processing_time=0.2,
            num_paths=2,
            total_points=80,
            total_length=150.0,
            avg_path_length=75.0,
            path_complexity=0.53,
            bbox_area=600.0,
            coverage_ratio=0.4,
            smoothness_score=0.6,
            efficiency_score=0.53
        )
        
        results = {
            "Engine1": mock_metrics_1,
            "Engine2": mock_metrics_2
        }
        
        # Mock image analysis
        image_analysis = {
            'image_type': 'test',
            'num_components': 2,
            'foreground_ratio': 0.3,
            'recommended_engines': ['Engine1']
        }
        
        report = self.comparator.generate_comparison_report(results, image_analysis)
        
        # Should generate a readable report
        self.assertIsInstance(report, str)
        self.assertIn("Engine Comparison Report", report)
        self.assertIn("Engine1", report)
        self.assertIn("Engine2", report)
        self.assertIn("test", report)  # image type
    
    def test_overall_score_calculation(self):
        """Test overall performance score calculation."""
        # High-quality metrics
        good_metrics = EngineMetrics(
            engine_name="GoodEngine",
            processing_time=0.05,  # Fast
            num_paths=5,
            total_points=50,
            total_length=100.0,
            avg_path_length=20.0,
            path_complexity=0.5,
            bbox_area=500.0,
            coverage_ratio=0.8,  # Good coverage
            smoothness_score=0.9,  # Very smooth
            efficiency_score=0.5  # Efficient (low points per length)
        )
        
        # Lower-quality metrics
        poor_metrics = EngineMetrics(
            engine_name="PoorEngine",
            processing_time=1.0,  # Slow
            num_paths=5,
            total_points=200,
            total_length=100.0,
            avg_path_length=20.0,
            path_complexity=2.0,
            bbox_area=500.0,
            coverage_ratio=0.3,  # Poor coverage
            smoothness_score=0.2,  # Not smooth
            efficiency_score=2.0  # Inefficient (high points per length)
        )
        
        good_score = self.comparator._calculate_overall_score(good_metrics)
        poor_score = self.comparator._calculate_overall_score(poor_metrics)
        
        # Good metrics should score higher
        self.assertGreater(good_score, poor_score)
        
        # Scores should be non-negative
        self.assertGreaterEqual(good_score, 0)
        self.assertGreaterEqual(poor_score, 0)
    
    def test_empty_results_handling(self):
        """Test handling of empty comparison results."""
        empty_results = {}
        
        report = self.comparator.generate_comparison_report(empty_results)
        
        # Should handle empty results gracefully
        self.assertIsInstance(report, str)
        self.assertIn("No engine results", report)


if __name__ == '__main__':
    unittest.main()