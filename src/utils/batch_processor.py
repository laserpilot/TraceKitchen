"""Batch processing utilities for OptiTrace."""

from typing import List, Dict, Any, Callable, Optional, Generator
import numpy as np
from pathlib import Path
import tempfile
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from preprocessing.image_prep import ImagePreprocessor
from engines.base import TracingEngine
from utils.svg_export import SVGExporter


class BatchProcessor:
    """Handle batch processing of multiple images."""
    
    def __init__(self, max_workers: int = 4):
        """Initialize batch processor.
        
        Args:
            max_workers: Maximum number of parallel workers
        """
        self.max_workers = max_workers
        self.preprocessor = ImagePreprocessor()
        self.exporter = SVGExporter()
    
    def process_batch(self, 
                     image_paths: List[Path],
                     engine: TracingEngine,
                     export_format: str = "svg",
                     progress_callback: Optional[Callable[[int, int, str], None]] = None) -> Dict[str, Any]:
        """Process a batch of images.
        
        Args:
            image_paths: List of image file paths
            engine: Tracing engine to use
            export_format: Export format ("svg", "csv", "both")
            progress_callback: Optional callback for progress updates
            
        Returns:
            Dictionary with batch processing results
        """
        results = []
        start_time = time.time()
        
        # Process images in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all jobs
            future_to_path = {
                executor.submit(self._process_single_image, path, engine): path 
                for path in image_paths
            }
            
            # Collect results as they complete
            for i, future in enumerate(as_completed(future_to_path)):
                path = future_to_path[future]
                
                if progress_callback:
                    progress_callback(i + 1, len(image_paths), path.name)
                
                try:
                    result = future.result()
                    result['filename'] = path.name
                    results.append(result)
                except Exception as e:
                    # Handle individual image failures
                    results.append({
                        'filename': path.name,
                        'success': False,
                        'error': str(e),
                        'paths': [],
                        'metrics': {},
                        'svg_content': ""
                    })
        
        # Calculate batch statistics
        total_time = time.time() - start_time
        successful = sum(1 for r in results if r.get('success', False))
        total_paths = sum(len(r.get('paths', [])) for r in results)
        
        batch_results = {
            'results': results,
            'summary': {
                'total_images': len(image_paths),
                'successful': successful,
                'failed': len(image_paths) - successful,
                'total_paths': total_paths,
                'total_time': total_time,
                'avg_time_per_image': total_time / len(image_paths) if image_paths else 0
            }
        }
        
        # Generate exports based on format
        if export_format in ["svg", "both"]:
            batch_results['svg_zip'] = self._create_svg_zip(results)
        
        if export_format in ["csv", "both"]:
            batch_results['csv_data'] = self._create_metrics_csv(results)
        
        return batch_results
    
    def _process_single_image(self, image_path: Path, engine: TracingEngine) -> Dict[str, Any]:
        """Process a single image.
        
        Args:
            image_path: Path to image file
            engine: Tracing engine to use
            
        Returns:
            Processing result dictionary
        """
        try:
            # Load image
            image = self.preprocessor.load_image(str(image_path))
            
            # Preprocess
            binary_image = self.preprocessor.prepare_for_tracing(image, invert=True)
            
            # Trace
            start_time = time.time()
            paths = engine.trace(binary_image)
            processing_time = time.time() - start_time
            
            # Calculate metrics
            metrics = self._calculate_metrics(paths, processing_time)
            
            # Generate SVG
            svg_content = ""
            if paths:
                with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
                    self.exporter.export_paths(paths, tmp.name)
                    tmp_path = Path(tmp.name)
                
                try:
                    svg_content = tmp_path.read_text()
                    tmp_path.unlink()  # Clean up
                except Exception:
                    svg_content = ""
            
            return {
                'success': True,
                'paths': paths,
                'metrics': metrics,
                'svg_content': svg_content
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'paths': [],
                'metrics': {},
                'svg_content': ""
            }
    
    def _calculate_metrics(self, paths: List[List[tuple]], processing_time: float) -> Dict[str, Any]:
        """Calculate metrics for traced paths.
        
        Args:
            paths: List of traced paths
            processing_time: Time taken for processing
            
        Returns:
            Metrics dictionary
        """
        if not paths:
            return {
                'num_paths': 0,
                'total_points': 0,
                'total_length': 0.0,
                'avg_path_length': 0.0,
                'processing_time': processing_time,
                'efficiency': 0.0
            }
        
        total_points = sum(len(path) for path in paths)
        total_length = 0.0
        
        for path in paths:
            if len(path) < 2:
                continue
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                total_length += np.sqrt(dx*dx + dy*dy)
        
        return {
            'num_paths': len(paths),
            'total_points': total_points,
            'total_length': total_length,
            'avg_path_length': total_length / len(paths) if paths else 0.0,
            'processing_time': processing_time,
            'efficiency': total_points / total_length if total_length > 0 else 0.0
        }
    
    def _create_svg_zip(self, results: List[Dict[str, Any]]) -> bytes:
        """Create ZIP file containing all SVG files.
        
        Args:
            results: List of processing results
            
        Returns:
            ZIP file content as bytes
        """
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for result in results:
                if result.get('success', False) and result.get('svg_content'):
                    filename = result['filename']
                    # Change extension to .svg
                    svg_filename = Path(filename).stem + '.svg'
                    zip_file.writestr(svg_filename, result['svg_content'])
        
        zip_buffer.seek(0)
        return zip_buffer.read()
    
    def _create_metrics_csv(self, results: List[Dict[str, Any]]) -> str:
        """Create CSV content with metrics data.
        
        Args:
            results: List of processing results
            
        Returns:
            CSV content as string
        """
        import csv
        import io
        
        csv_buffer = io.StringIO()
        
        # Define CSV headers
        headers = [
            'filename', 'success', 'num_paths', 'total_points', 
            'total_length', 'avg_path_length', 'processing_time', 'efficiency', 'error'
        ]
        
        writer = csv.DictWriter(csv_buffer, fieldnames=headers)
        writer.writeheader()
        
        for result in results:
            metrics = result.get('metrics', {})
            row = {
                'filename': result.get('filename', ''),
                'success': result.get('success', False),
                'num_paths': metrics.get('num_paths', 0),
                'total_points': metrics.get('total_points', 0),
                'total_length': metrics.get('total_length', 0.0),
                'avg_path_length': metrics.get('avg_path_length', 0.0),
                'processing_time': metrics.get('processing_time', 0.0),
                'efficiency': metrics.get('efficiency', 0.0),
                'error': result.get('error', '')
            }
            writer.writerow(row)
        
        csv_buffer.seek(0)
        return csv_buffer.read()


class BatchConfigManager:
    """Manage batch processing configurations."""
    
    def __init__(self):
        """Initialize config manager."""
        pass
    
    def get_preset_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get preset configurations for different use cases.
        
        Returns:
            Dictionary of preset configurations
        """
        return {
            "line_art_fast": {
                "engine": "centerline",
                "params": {
                    "smoothing_sigma": 0.5,
                    "min_path_length": 15,
                    "douglas_peucker_epsilon": 2.0
                },
                "description": "Fast processing for line art and sketches"
            },
            "line_art_quality": {
                "engine": "centerline",
                "params": {
                    "smoothing_sigma": 0.8,
                    "min_path_length": 5,
                    "douglas_peucker_epsilon": 0.5
                },
                "description": "High quality processing for line art"
            },
            "shapes_outline": {
                "engine": "contour",
                "params": {
                    "contour_mode": "external",
                    "min_contour_area": 100,
                    "douglas_peucker_epsilon": 1.0
                },
                "description": "Shape outlines and boundaries"
            },
            "smooth_curves": {
                "engine": "potrace",
                "params": {
                    "turnpolicy": "minority",
                    "turdsize": 2,
                    "alphamax": 1.0
                },
                "description": "Smooth curves and filled shapes"
            },
            "auto_optimize": {
                "engine": "hybrid",
                "params": {
                    "selection_mode": "best_quality",
                    "quality_threshold": 0.8
                },
                "description": "Automatic optimization for best quality"
            }
        }
    
    def create_custom_config(self, 
                           engine_name: str, 
                           params: Dict[str, Any],
                           description: str = "") -> Dict[str, Any]:
        """Create a custom configuration.
        
        Args:
            engine_name: Name of the engine
            params: Engine parameters
            description: Description of the configuration
            
        Returns:
            Configuration dictionary
        """
        return {
            "engine": engine_name,
            "params": params,
            "description": description or f"Custom {engine_name} configuration"
        }
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """Validate a configuration.
        
        Args:
            config: Configuration to validate
            
        Returns:
            True if valid, False otherwise
        """
        required_keys = ["engine", "params"]
        return all(key in config for key in required_keys)


class BatchAnalyzer:
    """Analyze batch processing results."""
    
    def __init__(self):
        """Initialize batch analyzer."""
        pass
    
    def analyze_batch_results(self, batch_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze batch processing results.
        
        Args:
            batch_results: Results from batch processing
            
        Returns:
            Analysis results
        """
        results = batch_results['results']
        summary = batch_results['summary']
        
        if not results:
            return {"analysis": "No results to analyze"}
        
        # Calculate detailed statistics
        successful_results = [r for r in results if r.get('success', False)]
        
        if not successful_results:
            return {"analysis": "No successful processing results"}
        
        # Metrics analysis
        processing_times = [r['metrics']['processing_time'] for r in successful_results]
        path_counts = [r['metrics']['num_paths'] for r in successful_results]
        efficiencies = [r['metrics']['efficiency'] for r in successful_results 
                       if r['metrics']['efficiency'] > 0]
        
        analysis = {
            "performance": {
                "avg_processing_time": np.mean(processing_times),
                "min_processing_time": np.min(processing_times),
                "max_processing_time": np.max(processing_times),
                "std_processing_time": np.std(processing_times)
            },
            "quality": {
                "avg_paths_per_image": np.mean(path_counts),
                "total_paths": np.sum(path_counts),
                "avg_efficiency": np.mean(efficiencies) if efficiencies else 0,
                "images_with_no_paths": len([r for r in successful_results 
                                           if r['metrics']['num_paths'] == 0])
            },
            "reliability": {
                "success_rate": summary['successful'] / summary['total_images'],
                "failure_rate": summary['failed'] / summary['total_images'],
                "avg_time_per_image": summary['avg_time_per_image']
            }
        }
        
        return analysis
    
    def generate_batch_report(self, 
                            batch_results: Dict[str, Any], 
                            analysis: Dict[str, Any]) -> str:
        """Generate a comprehensive batch processing report.
        
        Args:
            batch_results: Batch processing results
            analysis: Analysis results
            
        Returns:
            Formatted report string
        """
        summary = batch_results['summary']
        
        report = [
            "Batch Processing Report",
            "=" * 25,
            "",
            f"Images Processed: {summary['total_images']}",
            f"Successful: {summary['successful']} ({summary['successful']/summary['total_images']:.1%})",
            f"Failed: {summary['failed']} ({summary['failed']/summary['total_images']:.1%})",
            f"Total Paths: {summary['total_paths']}",
            f"Total Time: {summary['total_time']:.2f}s",
            f"Average Time per Image: {summary['avg_time_per_image']:.2f}s",
            ""
        ]
        
        if "performance" in analysis:
            perf = analysis["performance"]
            report.extend([
                "Performance Analysis:",
                f"  Average processing time: {perf['avg_processing_time']:.3f}s",
                f"  Fastest image: {perf['min_processing_time']:.3f}s",
                f"  Slowest image: {perf['max_processing_time']:.3f}s",
                f"  Time variation (std): {perf['std_processing_time']:.3f}s",
                ""
            ])
        
        if "quality" in analysis:
            quality = analysis["quality"]
            report.extend([
                "Quality Analysis:",
                f"  Average paths per image: {quality['avg_paths_per_image']:.1f}",
                f"  Total paths generated: {quality['total_paths']}",
                f"  Average efficiency: {quality['avg_efficiency']:.2f}",
                f"  Images with no paths: {quality['images_with_no_paths']}",
                ""
            ])
        
        return "\n".join(report)