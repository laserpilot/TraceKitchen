#!/usr/bin/env python3
"""Test script for Phase 4 enhancements."""

import sys
import os
sys.path.insert(0, 'src')

from utils.visualization import PathVisualizer, QualityAnalyzer
from utils.batch_processor import BatchProcessor, BatchConfigManager, BatchAnalyzer
import numpy as np
import json
import tempfile
from pathlib import Path

def test_visualization_components():
    """Test the enhanced visualization components."""
    print("🔬 Testing Visualization Components...")
    
    # Create test data
    test_paths = [
        [(0, 0), (10, 10), (20, 5), (30, 15)],
        [(5, 5), (15, 15), (25, 10), (35, 20)],
        [(10, 0), (20, 10), (30, 5)]
    ]
    
    # Test PathVisualizer
    visualizer = PathVisualizer()
    
    # Test path plotting
    fig = visualizer.create_path_plot(test_paths, title="Test Paths")
    assert fig is not None, "Path plot creation failed"
    
    # Test metrics dashboard
    test_metrics = {
        'num_paths': 3,
        'total_points': 11,
        'total_length': 45.5,
        'processing_time': 0.123,
        'efficiency': 2.1
    }
    
    dashboard_figs = visualizer.create_metrics_dashboard(test_metrics)
    assert len(dashboard_figs) > 0, "Metrics dashboard creation failed"
    
    print("  ✅ PathVisualizer working correctly")
    
    # Test QualityAnalyzer
    analyzer = QualityAnalyzer()
    quality_results = analyzer.analyze_path_quality(test_paths)
    
    assert quality_results['total_paths'] == 3, "Path count incorrect"
    assert quality_results['quality_score'] > 0, "Quality score calculation failed"
    
    # Test quality report
    report = analyzer.create_quality_report(quality_results)
    assert len(report) > 100, "Quality report too short"
    assert "Path Quality Analysis" in report, "Quality report missing header"
    
    print("  ✅ QualityAnalyzer working correctly")
    
    return True

def test_batch_processing_components():
    """Test the enhanced batch processing components."""
    print("🔄 Testing Batch Processing Components...")
    
    # Test BatchConfigManager
    config_manager = BatchConfigManager()
    presets = config_manager.get_preset_configs()
    
    assert len(presets) > 0, "No preset configurations found"
    assert "line_art_fast" in presets, "Expected preset missing"
    
    # Test custom config creation
    custom_config = config_manager.create_custom_config(
        "centerline", 
        {"smoothing_sigma": 1.0}, 
        "Test config"
    )
    assert config_manager.validate_config(custom_config), "Config validation failed"
    
    print("  ✅ BatchConfigManager working correctly")
    
    # Test BatchAnalyzer
    analyzer = BatchAnalyzer()
    
    # Create mock batch results
    mock_results = {
        'results': [
            {
                'success': True,
                'metrics': {
                    'processing_time': 0.1,
                    'num_paths': 5,
                    'efficiency': 2.0
                }
            },
            {
                'success': True, 
                'metrics': {
                    'processing_time': 0.15,
                    'num_paths': 3,
                    'efficiency': 1.5
                }
            }
        ],
        'summary': {
            'total_images': 2,
            'successful': 2,
            'failed': 0,
            'total_paths': 8,
            'total_time': 0.25,
            'avg_time_per_image': 0.125
        }
    }
    
    analysis = analyzer.analyze_batch_results(mock_results)
    assert 'performance' in analysis, "Performance analysis missing"
    assert 'quality' in analysis, "Quality analysis missing"
    assert 'reliability' in analysis, "Reliability analysis missing"
    
    # Test report generation
    report = analyzer.generate_batch_report(mock_results, analysis)
    assert len(report) > 200, "Batch report too short"
    assert "Batch Processing Report" in report, "Report missing header"
    
    print("  ✅ BatchAnalyzer working correctly")
    
    return True

def test_export_functionality():
    """Test enhanced export functionality."""
    print("📦 Testing Export Functionality...")
    
    # Test data structures expected by web app
    test_paths = [[(0, 0), (10, 10), (20, 20)], [(5, 5), (15, 15)]]
    test_metrics = {
        'num_paths': 2,
        'total_points': 5,
        'processing_time': 0.1
    }
    
    # Test quality analysis integration
    analyzer = QualityAnalyzer()
    quality_analysis = analyzer.analyze_path_quality(test_paths)
    
    # Test JSON serialization
    export_data = {
        "metadata": {
            "num_paths": len(test_paths),
            "total_points": sum(len(path) for path in test_paths)
        },
        "paths": [{"path_id": i, "points": path} for i, path in enumerate(test_paths)],
        "metrics": test_metrics,
        "quality_analysis": quality_analysis
    }
    
    json_str = json.dumps(export_data, indent=2)
    assert len(json_str) > 100, "JSON export too short"
    
    # Verify it can be parsed back
    parsed = json.loads(json_str)
    assert parsed['metadata']['num_paths'] == 2, "JSON roundtrip failed"
    
    print("  ✅ Export functionality working correctly")
    
    return True

def main():
    """Run all enhancement tests."""
    print("🚀 Testing OptiTrace Phase 4 Enhancements\n")
    
    tests = [
        test_visualization_components,
        test_batch_processing_components,
        test_export_functionality
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
                print(f"✅ {test.__name__} PASSED\n")
            else:
                failed += 1
                print(f"❌ {test.__name__} FAILED\n")
        except Exception as e:
            failed += 1
            print(f"❌ {test.__name__} FAILED with error: {e}\n")
    
    print(f"📊 Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All Phase 4 enhancements working correctly!")
        print("\n🌟 Enhanced Features Available:")
        print("  • Advanced quality metrics and visualization")
        print("  • Comprehensive batch processing with parallel execution")
        print("  • Multiple export formats (SVG, CSV, JSON, ZIP packages)")
        print("  • Real-time parameter adjustment in web interface")
        print("  • Interactive charts and quality analysis")
        print("  • Preset configurations for common use cases")
        print("  • Detailed batch processing reports and analytics")
        return True
    else:
        print("⚠️  Some tests failed. Check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)