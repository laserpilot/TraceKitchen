"""Visualization utilities for OptiTrace web interface."""

import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd


class PathVisualizer:
    """Visualize traced paths and quality metrics."""
    
    def __init__(self):
        """Initialize path visualizer."""
        pass
    
    def create_path_plot(self, 
                        paths: List[List[Tuple[float, float]]], 
                        title: str = "Traced Paths",
                        show_points: bool = False,
                        color_by_path: bool = True) -> go.Figure:
        """Create an interactive plot of traced paths.
        
        Args:
            paths: List of paths to visualize
            title: Plot title
            show_points: Whether to show individual points
            color_by_path: Whether to color each path differently
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        if not paths:
            fig.add_annotation(
                text="No paths to display",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="gray")
            )
            fig.update_layout(title=title)
            return fig
        
        # Color palette for different paths
        colors = px.colors.qualitative.Set1
        
        for i, path in enumerate(paths):
            if len(path) < 2:
                continue
            
            x_coords = [point[0] for point in path]
            y_coords = [point[1] for point in path]
            
            # Invert y-axis to match image coordinates
            y_coords = [-y for y in y_coords]
            
            color = colors[i % len(colors)] if color_by_path else 'blue'
            
            # Add path line
            fig.add_trace(go.Scatter(
                x=x_coords,
                y=y_coords,
                mode='lines+markers' if show_points else 'lines',
                name=f'Path {i+1}',
                line=dict(color=color, width=2),
                marker=dict(size=3) if show_points else dict(),
                hovertemplate=f'Path {i+1}<br>Points: {len(path)}<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="X (pixels)",
            yaxis_title="Y (pixels)",
            hovermode='closest',
            showlegend=len(paths) <= 10,  # Hide legend if too many paths
            height=500
        )
        
        # Equal aspect ratio
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        
        return fig
    
    def create_metrics_dashboard(self, metrics: Dict[str, Any]) -> List[go.Figure]:
        """Create a dashboard of quality metrics visualizations.
        
        Args:
            metrics: Dictionary of metrics
            
        Returns:
            List of Plotly figures
        """
        figures = []
        
        # 1. Basic metrics gauge chart
        if metrics.get('efficiency', 0) > 0:
            efficiency_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=min(metrics['efficiency'], 5),  # Cap for display
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Efficiency (points/px)"},
                delta={'reference': 2.0},
                gauge={
                    'axis': {'range': [None, 5]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 1], 'color': "lightgray"},
                        {'range': [1, 3], 'color': "gray"},
                        {'range': [3, 5], 'color': "lightblue"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 3
                    }
                }
            ))
            efficiency_fig.update_layout(height=300)
            figures.append(efficiency_fig)
        
        # 2. Processing time vs quality scatter
        if all(k in metrics for k in ['processing_time', 'num_paths', 'total_length']):
            quality_score = metrics['num_paths'] * metrics['total_length'] / max(metrics['processing_time'], 0.001)
            
            scatter_fig = go.Figure()
            scatter_fig.add_trace(go.Scatter(
                x=[metrics['processing_time']],
                y=[quality_score],
                mode='markers',
                marker=dict(size=15, color='blue'),
                name='Current Result',
                hovertemplate='Time: %{x:.3f}s<br>Quality: %{y:.1f}<extra></extra>'
            ))
            
            scatter_fig.update_layout(
                title="Processing Time vs Quality",
                xaxis_title="Processing Time (s)",
                yaxis_title="Quality Score",
                height=300
            )
            figures.append(scatter_fig)
        
        return figures
    
    def create_comparison_chart(self, 
                              comparison_data: Dict[str, Any]) -> List[go.Figure]:
        """Create comparison charts for multiple engines.
        
        Args:
            comparison_data: Engine comparison results
            
        Returns:
            List of comparison figures
        """
        figures = []
        metrics = comparison_data.get('engine_metrics', {})
        
        if not metrics:
            return figures
        
        # Prepare data for visualization
        engines = list(metrics.keys())
        processing_times = [m.processing_time for m in metrics.values()]
        num_paths = [m.num_paths for m in metrics.values()]
        smoothness_scores = [m.smoothness_score for m in metrics.values()]
        efficiency_scores = [m.efficiency_score for m in metrics.values()]
        
        # 1. Processing time comparison
        time_fig = go.Figure(data=[
            go.Bar(x=engines, y=processing_times, name='Processing Time')
        ])
        time_fig.update_layout(
            title="Processing Time Comparison",
            xaxis_title="Engine",
            yaxis_title="Time (seconds)",
            height=400
        )
        figures.append(time_fig)
        
        # 2. Quality metrics radar chart
        if len(engines) <= 5:  # Only create radar for reasonable number of engines
            radar_fig = go.Figure()
            
            for i, engine in enumerate(engines):
                m = metrics[engine]
                # Normalize efficiency score (invert and scale 0-1)
                norm_efficiency = 1.0 / (1.0 + m.efficiency_score)
                
                radar_fig.add_trace(go.Scatterpolar(
                    r=[m.smoothness_score, norm_efficiency, m.coverage_ratio],
                    theta=['Smoothness', 'Efficiency', 'Coverage'],
                    fill='toself',
                    name=engine
                ))
            
            radar_fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title="Quality Metrics Comparison",
                height=500
            )
            figures.append(radar_fig)
        
        # 3. Paths and points comparison
        metrics_fig = go.Figure()
        metrics_fig.add_trace(go.Bar(
            x=engines,
            y=num_paths,
            name='Number of Paths',
            yaxis='y1'
        ))
        
        total_points = [m.total_points for m in metrics.values()]
        metrics_fig.add_trace(go.Scatter(
            x=engines,
            y=total_points,
            name='Total Points',
            yaxis='y2',
            mode='lines+markers'
        ))
        
        metrics_fig.update_layout(
            title="Paths and Points Comparison",
            xaxis_title="Engine",
            yaxis=dict(title="Number of Paths", side="left"),
            yaxis2=dict(title="Total Points", side="right", overlaying="y"),
            height=400
        )
        figures.append(metrics_fig)
        
        return figures
    
    def create_batch_summary_charts(self, 
                                   batch_results: Dict[str, Any]) -> List[go.Figure]:
        """Create summary charts for batch processing results.
        
        Args:
            batch_results: Batch processing results
            
        Returns:
            List of summary figures
        """
        figures = []
        results = batch_results.get('results', [])
        summary = batch_results.get('summary', {})
        
        if not results:
            return figures
        
        # 1. Success/Failure pie chart
        success_fig = go.Figure(data=[go.Pie(
            labels=['Successful', 'Failed'],
            values=[summary.get('successful', 0), summary.get('failed', 0)],
            hole=0.3
        )])
        success_fig.update_layout(
            title="Batch Processing Success Rate",
            height=400
        )
        figures.append(success_fig)
        
        # 2. Processing time distribution
        successful_results = [r for r in results if r.get('success', False)]
        if successful_results:
            processing_times = [r['metrics']['processing_time'] for r in successful_results]
            
            time_dist_fig = go.Figure(data=[
                go.Histogram(x=processing_times, nbinsx=20)
            ])
            time_dist_fig.update_layout(
                title="Processing Time Distribution",
                xaxis_title="Processing Time (s)",
                yaxis_title="Number of Images",
                height=400
            )
            figures.append(time_dist_fig)
        
        # 3. Paths per image scatter
        if successful_results:
            filenames = [r['filename'] for r in successful_results]
            path_counts = [r['metrics']['num_paths'] for r in successful_results]
            
            paths_fig = go.Figure(data=[
                go.Scatter(
                    x=list(range(len(filenames))),
                    y=path_counts,
                    mode='markers',
                    text=filenames,
                    hovertemplate='%{text}<br>Paths: %{y}<extra></extra>'
                )
            ])
            paths_fig.update_layout(
                title="Paths per Image",
                xaxis_title="Image Index",
                yaxis_title="Number of Paths",
                height=400
            )
            figures.append(paths_fig)
        
        return figures


class QualityAnalyzer:
    """Analyze and visualize tracing quality."""
    
    def __init__(self):
        """Initialize quality analyzer."""
        pass
    
    def analyze_path_quality(self, paths: List[List[Tuple[float, float]]]) -> Dict[str, Any]:
        """Analyze the quality of traced paths.
        
        Args:
            paths: List of traced paths
            
        Returns:
            Quality analysis results
        """
        if not paths:
            return {
                "total_paths": 0,
                "quality_score": 0.0,
                "complexity_metrics": {},
                "geometric_metrics": {}
            }
        
        # Basic metrics
        total_paths = len(paths)
        total_points = sum(len(path) for path in paths)
        
        # Calculate path lengths and complexity
        path_lengths = []
        path_complexities = []
        
        for path in paths:
            if len(path) < 2:
                continue
            
            # Calculate length
            length = 0.0
            for i in range(1, len(path)):
                dx = path[i][0] - path[i-1][0]
                dy = path[i][1] - path[i-1][1]
                length += np.sqrt(dx*dx + dy*dy)
            path_lengths.append(length)
            
            # Calculate complexity (points per unit length)
            complexity = len(path) / max(length, 1.0)
            path_complexities.append(complexity)
        
        # Geometric analysis
        all_points = [point for path in paths for point in path]
        if all_points:
            x_coords = [p[0] for p in all_points]
            y_coords = [p[1] for p in all_points]
            
            bounding_box = {
                "min_x": min(x_coords),
                "max_x": max(x_coords),
                "min_y": min(y_coords),
                "max_y": max(y_coords)
            }
            
            bbox_area = (bounding_box["max_x"] - bounding_box["min_x"]) * \
                       (bounding_box["max_y"] - bounding_box["min_y"])
        else:
            bounding_box = {"min_x": 0, "max_x": 0, "min_y": 0, "max_y": 0}
            bbox_area = 0
        
        # Calculate overall quality score (0-1)
        if path_lengths:
            avg_length = np.mean(path_lengths)
            avg_complexity = np.mean(path_complexities)
            
            # Quality factors (higher is better)
            length_factor = min(avg_length / 100, 1.0)  # Normalize to reasonable scale
            complexity_factor = max(0, 1.0 - avg_complexity / 5.0)  # Lower complexity is better
            coverage_factor = min(total_points / max(bbox_area / 1000, 1), 1.0)
            
            quality_score = (length_factor + complexity_factor + coverage_factor) / 3.0
        else:
            quality_score = 0.0
        
        return {
            "total_paths": total_paths,
            "total_points": total_points,
            "quality_score": quality_score,
            "complexity_metrics": {
                "avg_path_length": np.mean(path_lengths) if path_lengths else 0,
                "std_path_length": np.std(path_lengths) if path_lengths else 0,
                "avg_complexity": np.mean(path_complexities) if path_complexities else 0,
                "path_length_distribution": path_lengths
            },
            "geometric_metrics": {
                "bounding_box": bounding_box,
                "bbox_area": bbox_area,
                "point_density": total_points / max(bbox_area, 1)
            }
        }
    
    def create_quality_report(self, quality_analysis: Dict[str, Any]) -> str:
        """Create a human-readable quality report.
        
        Args:
            quality_analysis: Results from analyze_path_quality
            
        Returns:
            Formatted quality report
        """
        report = [
            "Path Quality Analysis",
            "=" * 20,
            "",
            f"Total Paths: {quality_analysis['total_paths']}",
            f"Total Points: {quality_analysis['total_points']}",
            f"Overall Quality Score: {quality_analysis['quality_score']:.2f}/1.0",
            ""
        ]
        
        complexity = quality_analysis.get('complexity_metrics', {})
        if complexity:
            report.extend([
                "Complexity Analysis:",
                f"  Average path length: {complexity.get('avg_path_length', 0):.1f} pixels",
                f"  Path length variation: ±{complexity.get('std_path_length', 0):.1f} pixels",
                f"  Average complexity: {complexity.get('avg_complexity', 0):.2f} points/pixel",
                ""
            ])
        
        geometric = quality_analysis.get('geometric_metrics', {})
        if geometric:
            bbox = geometric.get('bounding_box', {})
            report.extend([
                "Geometric Analysis:",
                f"  Bounding box: ({bbox.get('min_x', 0):.0f}, {bbox.get('min_y', 0):.0f}) to "
                f"({bbox.get('max_x', 0):.0f}, {bbox.get('max_y', 0):.0f})",
                f"  Coverage area: {geometric.get('bbox_area', 0):.0f} square pixels",
                f"  Point density: {geometric.get('point_density', 0):.3f} points/pixel²",
                ""
            ])
        
        # Quality assessment
        quality_score = quality_analysis['quality_score']
        if quality_score >= 0.8:
            assessment = "Excellent - High quality vectorization"
        elif quality_score >= 0.6:
            assessment = "Good - Suitable for most applications"
        elif quality_score >= 0.4:
            assessment = "Fair - May need parameter adjustment"
        else:
            assessment = "Poor - Consider different engine or settings"
        
        report.extend([
            "Quality Assessment:",
            f"  {assessment}",
            ""
        ])
        
        return "\n".join(report)