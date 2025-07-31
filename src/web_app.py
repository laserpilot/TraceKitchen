"""Streamlit web interface for OptiTrace with real-time parameter adjustment."""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import tempfile
import io
import base64
import json
from pathlib import Path
import time

# Import OptiTrace modules
from preprocessing.image_prep import ImagePreprocessor
from engines.centerline import CenterlineEngine
from engines.contour import ContourEngine
from engines.hybrid import HybridEngine
from engines.weighted_centerline import WeightedCenterlineEngine
from utils.svg_export import SVGExporter
from utils.engine_comparison import EngineComparator
from utils.visualization import PathVisualizer, QualityAnalyzer
from utils.batch_processor import BatchProcessor, BatchConfigManager

try:
    from engines.potrace import PotraceEngine
    POTRACE_AVAILABLE = True
except ImportError:
    POTRACE_AVAILABLE = False


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="OptiTrace - Interactive Vectorization",
        page_icon="🎨",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🎨 OptiTrace - Interactive Vectorization")
    st.markdown("*Multi-engine image vectorization for pen plotting*")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Interactive Tracing", "Engine Comparison", "Batch Processing", "Help"]
    )
    
    if page == "Interactive Tracing":
        interactive_tracing_page()
    elif page == "Engine Comparison":
        engine_comparison_page()
    elif page == "Batch Processing":
        batch_processing_page()
    elif page == "Help":
        help_page()


def interactive_tracing_page():
    """Interactive tracing with real-time parameter adjustment."""
    st.header("Interactive Tracing")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload your artwork for vectorization"
    )
    
    if uploaded_file is not None:
        # Load and display original image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            st.info(f"Size: {image.size[0]} × {image.size[1]} pixels")
        
        with col2:
            st.subheader("Vectorized Preview")
            
            # Engine selection
            engine_options = ["Hybrid (Auto)", "Centerline", "Contour"]
            if POTRACE_AVAILABLE:
                engine_options.append("Potrace")
            
            selected_engine = st.selectbox("Tracing Engine:", engine_options)
            
            # Real-time parameter adjustment
            with st.expander("⚙️ Engine Parameters", expanded=True):
                params = get_engine_parameters(selected_engine)
            
            # Trace button and auto-refresh
            auto_update = st.checkbox("Auto-update preview", value=True)
            manual_update = st.button("Update Preview")
            
            if auto_update or manual_update:
                with st.spinner("Tracing..."):
                    traced_paths, metrics, svg_content = trace_image(
                        image_array, selected_engine, params
                    )
                
                if traced_paths:
                    # Display SVG preview
                    display_svg_preview(svg_content)
                    
                    # Display metrics
                    display_metrics(metrics, traced_paths)
                    
                    # Export options
                    export_section(svg_content, traced_paths, metrics)
                else:
                    st.error("No paths were traced. Try adjusting the parameters.")


def get_engine_parameters(engine_name):
    """Get parameter controls for the selected engine."""
    params = {}
    
    if engine_name == "Hybrid (Auto)":
        params['selection_mode'] = st.selectbox(
            "Selection Mode:", 
            ["auto", "best_quality", "fastest", "compare_all"],
            help="How to select the best engine"
        )
        params['quality_threshold'] = st.slider(
            "Quality Threshold:", 0.0, 1.0, 0.7, 0.1,
            help="Minimum quality score to accept"
        )
        
    elif engine_name in ["Centerline", "Contour"]:
        params['smoothing_sigma'] = st.slider(
            "Smoothing:", 0.0, 3.0, 0.8, 0.1,
            help="Gaussian smoothing before processing"
        )
        params['min_path_length'] = st.slider(
            "Min Path Length:", 1, 50, 10,
            help="Minimum path length in pixels"
        )
        params['douglas_peucker_epsilon'] = st.slider(
            "Simplification:", 0.0, 5.0, 1.0, 0.1,
            help="Path simplification tolerance"
        )
        
        if engine_name == "Contour":
            params['contour_mode'] = st.selectbox(
                "Contour Mode:", 
                ["external", "list", "ccomp", "tree"],
                help="Contour detection mode"
            )
            params['min_contour_area'] = st.slider(
                "Min Area:", 10, 1000, 50,
                help="Minimum contour area in pixels"
            )
    
    elif engine_name == "Potrace":
        params['turnpolicy'] = st.selectbox(
            "Turn Policy:", 
            ["minority", "majority", "black", "white", "left", "right"],
            help="How to resolve ambiguities in path direction"
        )
        params['turdsize'] = st.slider(
            "Noise Suppression:", 0, 10, 2,
            help="Suppress speckles of up to this size"
        )
        params['alphamax'] = st.slider(
            "Corner Threshold:", 0.0, 2.0, 1.0, 0.1,
            help="Corner threshold parameter"
        )
    
    # Common preprocessing options
    st.subheader("Preprocessing")
    params['invert'] = st.checkbox(
        "Invert Image", value=True,
        help="Invert colors (for black lines on white background)"
    )
    params['threshold'] = st.slider(
        "Binary Threshold:", 0, 255, 127,
        help="Threshold for black/white conversion"
    )
    
    return params


def trace_image(image_array, engine_name, params):
    """Trace image with selected engine and parameters."""
    try:
        # Preprocess image
        preprocessor = ImagePreprocessor()
        if params.get('invert', True):
            binary_image = preprocessor.prepare_for_tracing(image_array, invert=True)
        else:
            # Convert to binary using threshold
            if len(image_array.shape) == 3:
                gray = np.dot(image_array[...,:3], [0.2989, 0.5870, 0.1140])
            else:
                gray = image_array.copy()
            binary_image = np.where(gray > params.get('threshold', 127), 255, 0).astype(np.uint8)
        
        # Create engine
        engine = create_engine(engine_name, params)
        
        # Trace paths
        start_time = time.time()
        paths = engine.trace(binary_image)
        processing_time = time.time() - start_time
        
        # Calculate metrics
        if paths:
            total_points = sum(len(path) for path in paths)
            total_length = 0.0
            for path in paths:
                if len(path) < 2:
                    continue
                for i in range(1, len(path)):
                    dx = path[i][0] - path[i-1][0]
                    dy = path[i][1] - path[i-1][1]
                    total_length += np.sqrt(dx*dx + dy*dy)
            
            metrics = {
                'num_paths': len(paths),
                'total_points': total_points,
                'total_length': total_length,
                'avg_path_length': total_length / len(paths) if paths else 0,
                'processing_time': processing_time,
                'efficiency': total_points / total_length if total_length > 0 else 0
            }
        else:
            metrics = {
                'num_paths': 0,
                'total_points': 0,
                'total_length': 0.0,
                'avg_path_length': 0.0,
                'processing_time': processing_time,
                'efficiency': 0
            }
        
        # Generate SVG
        svg_content = generate_svg(paths)
        
        return paths, metrics, svg_content
        
    except Exception as e:
        st.error(f"Error during tracing: {str(e)}")
        return [], {}, ""


def create_engine(engine_name, params):
    """Create engine instance with parameters."""
    if engine_name == "Hybrid (Auto)":
        return HybridEngine(
            selection_mode=params.get('selection_mode', 'auto'),
            quality_threshold=params.get('quality_threshold', 0.7)
        )
    elif engine_name == "Centerline":
        return CenterlineEngine(
            smoothing_sigma=params.get('smoothing_sigma', 0.8),
            min_path_length=params.get('min_path_length', 10),
            douglas_peucker_epsilon=params.get('douglas_peucker_epsilon', 1.0)
        )
    elif engine_name == "Contour":
        return ContourEngine(
            contour_mode=params.get('contour_mode', 'external'),
            smoothing_sigma=params.get('smoothing_sigma', 1.0),
            min_contour_area=params.get('min_contour_area', 50),
            douglas_peucker_epsilon=params.get('douglas_peucker_epsilon', 2.0)
        )
    elif engine_name == "Potrace" and POTRACE_AVAILABLE:
        return PotraceEngine(
            turnpolicy=params.get('turnpolicy', 'minority'),
            turdsize=params.get('turdsize', 2),
            alphamax=params.get('alphamax', 1.0)
        )
    else:
        return CenterlineEngine()


def generate_svg(paths):
    """Generate SVG content from paths."""
    if not paths:
        return ""
    
    # Create temporary SVG
    exporter = SVGExporter(width=210, height=297)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
        exporter.export_paths(paths, tmp.name)
        tmp_path = tmp.name
    
    # Read SVG content
    try:
        with open(tmp_path, 'r') as f:
            svg_content = f.read()
        Path(tmp_path).unlink()  # Clean up
        return svg_content
    except Exception:
        return ""


def display_svg_preview(svg_content):
    """Display SVG preview in Streamlit."""
    if svg_content:
        st.markdown("### Preview")
        st.components.v1.html(svg_content, height=400)
    else:
        st.warning("No preview available")


def display_metrics(metrics, paths=None):
    """Display tracing metrics with enhanced visualizations."""
    if metrics.get('num_paths', 0) > 0:
        st.markdown("### Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Paths", metrics['num_paths'])
        
        with col2:
            st.metric("Points", metrics['total_points'])
        
        with col3:
            st.metric("Length", f"{metrics['total_length']:.1f}px")
        
        with col4:
            st.metric("Time", f"{metrics['processing_time']:.3f}s")
        
        # Enhanced visualization using PathVisualizer
        visualizer = PathVisualizer()
        
        # Create metrics dashboard
        metric_figures = visualizer.create_metrics_dashboard(metrics)
        
        if metric_figures:
            col1, col2 = st.columns(2)
            
            for i, fig in enumerate(metric_figures):
                with col1 if i % 2 == 0 else col2:
                    st.plotly_chart(fig, use_container_width=True)
        
        # Path visualization if available
        if paths:
            path_fig = visualizer.create_path_plot(
                paths, 
                title="Traced Paths Preview",
                show_points=False,
                color_by_path=True
            )
            st.plotly_chart(path_fig, use_container_width=True)
        
        # Quality analysis
        if paths:
            quality_analyzer = QualityAnalyzer()
            quality_analysis = quality_analyzer.analyze_path_quality(paths)
            
            with st.expander("📊 Detailed Quality Analysis", expanded=False):
                quality_report = quality_analyzer.create_quality_report(quality_analysis)
                st.text(quality_report)


def export_section(svg_content, paths, metrics):
    """Enhanced export options section."""
    if svg_content and paths:
        st.markdown("### Export Options")
        
        # Export format selection
        export_format = st.selectbox(
            "Export Format:",
            ["SVG", "CSV (Metrics)", "JSON (Paths)", "Combined Package"],
            help="Choose export format for your traced data"
        )
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if export_format in ["SVG", "Combined Package"]:
                # Canvas size options
                st.subheader("Canvas Settings")
                canvas_width = st.number_input("Width (mm)", value=210, min_value=50, max_value=500)
                canvas_height = st.number_input("Height (mm)", value=297, min_value=50, max_value=500)
                stroke_width = st.number_input("Stroke Width (mm)", value=0.5, min_value=0.1, max_value=5.0, step=0.1)
                
                # Regenerate SVG with custom settings
                custom_exporter = SVGExporter(width=canvas_width, height=canvas_height)
                with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
                    custom_exporter.export_paths(paths, tmp.name, stroke_width=stroke_width)
                    custom_svg = Path(tmp.name).read_text()
                    Path(tmp.name).unlink()
                
                st.download_button(
                    label="📄 Download SVG",
                    data=custom_svg,
                    file_name="traced_image.svg",
                    mime="image/svg+xml"
                )
        
        with col2:
            if export_format in ["CSV (Metrics)", "Combined Package"]:
                st.subheader("Metrics Export")
                
                # Enhanced metrics with quality analysis
                quality_analyzer = QualityAnalyzer()
                quality_analysis = quality_analyzer.analyze_path_quality(paths)
                
                # Combine metrics and quality analysis
                combined_metrics = {**metrics, **quality_analysis}
                metrics_df = pd.DataFrame([combined_metrics])
                csv_data = metrics_df.to_csv(index=False)
                
                st.download_button(
                    label="📊 Download Metrics CSV",
                    data=csv_data,
                    file_name="tracing_metrics.csv",
                    mime="text/csv"
                )
        
        with col3:
            if export_format in ["JSON (Paths)", "Combined Package"]:
                st.subheader("Path Data Export")
                
                # Convert paths to JSON format
                paths_data = {
                    "metadata": {
                        "num_paths": len(paths),
                        "total_points": sum(len(path) for path in paths),
                        "export_timestamp": time.time()
                    },
                    "paths": [
                        {"path_id": i, "points": path} 
                        for i, path in enumerate(paths)
                    ],
                    "metrics": metrics
                }
                
                json_data = json.dumps(paths_data, indent=2)
                
                st.download_button(
                    label="🔗 Download JSON",
                    data=json_data,
                    file_name="traced_paths.json",
                    mime="application/json"
                )
        
        # Combined package export
        if export_format == "Combined Package":
            st.markdown("---")
            st.subheader("📦 Complete Package")
            
            # Create ZIP package
            if st.button("Generate Package"):
                with st.spinner("Creating package..."):
                    package_data = create_export_package(
                        svg_content=custom_svg if 'custom_svg' in locals() else svg_content,
                        paths=paths,
                        metrics=metrics,
                        quality_analysis=quality_analysis
                    )
                
                st.download_button(
                    label="📦 Download Complete Package",
                    data=package_data,
                    file_name="optitrace_export.zip",
                    mime="application/zip"
                )


def engine_comparison_page():
    """Engine comparison page."""
    st.header("Engine Comparison")
    st.markdown("Compare different tracing engines on your artwork")
    
    uploaded_file = st.file_uploader(
        "Upload an image for comparison",
        type=['png', 'jpg', 'jpeg'],
        key="comparison_upload"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        st.image(image, caption="Test Image", width=400)
        
        if st.button("Run Comparison"):
            with st.spinner("Comparing engines..."):
                results = compare_engines(image_array)
            
            if results:
                display_comparison_results(results)


def compare_engines(image_array):
    """Compare all available engines."""
    try:
        # Preprocess image
        preprocessor = ImagePreprocessor()
        binary_image = preprocessor.prepare_for_tracing(image_array, invert=True)
        
        # Create hybrid engine for comparison
        hybrid_engine = HybridEngine()
        
        # Perform comparison
        comparison_results = hybrid_engine.compare_all_engines(binary_image)
        
        return comparison_results
        
    except Exception as e:
        st.error(f"Error during comparison: {str(e)}")
        return None


def display_comparison_results(results):
    """Display engine comparison results."""
    metrics = results['engine_metrics']
    analysis = results['image_analysis']
    
    # Image analysis
    st.subheader("Image Analysis")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Image Type", analysis['image_type'])
    
    with col2:
        st.metric("Components", analysis['num_components'])
    
    with col3:
        st.metric("Foreground", f"{analysis['foreground_ratio']:.1%}")
    
    # Engine metrics comparison
    st.subheader("Engine Performance")
    
    if metrics:
        # Create DataFrame for visualization
        df_data = []
        for engine_name, engine_metrics in metrics.items():
            df_data.append({
                'Engine': engine_name,
                'Paths': engine_metrics.num_paths,
                'Points': engine_metrics.total_points,
                'Length': engine_metrics.total_length,
                'Time (s)': engine_metrics.processing_time,
                'Efficiency': engine_metrics.efficiency_score,
                'Smoothness': engine_metrics.smoothness_score,
                'Coverage': engine_metrics.coverage_ratio
            })
        
        df = pd.DataFrame(df_data)
        
        # Display metrics table
        st.dataframe(df, use_container_width=True)
        
        # Enhanced visualization using PathVisualizer
        visualizer = PathVisualizer()
        comparison_figures = visualizer.create_comparison_chart(results)
        
        if comparison_figures:
            # Display all comparison charts
            for i, fig in enumerate(comparison_figures):
                st.plotly_chart(fig, use_container_width=True)
        else:
            # Fallback to original visualization
            col1, col2 = st.columns(2)
            
            with col1:
                # Processing time comparison
                fig_time = px.bar(df, x='Engine', y='Time (s)', 
                                title="Processing Time Comparison")
                st.plotly_chart(fig_time, use_container_width=True)
            
            with col2:
                # Quality metrics radar chart
                fig_radar = go.Figure()
                
                for _, row in df.iterrows():
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[row['Smoothness'], 1/(1+row['Efficiency']), row['Coverage']],
                        theta=['Smoothness', 'Efficiency', 'Coverage'],
                        fill='toself',
                        name=row['Engine']
                    ))
                
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1]
                        )),
                    showlegend=True,
                    title="Quality Metrics Comparison"
                )
                st.plotly_chart(fig_radar, use_container_width=True)
    
    # Recommendations
    st.subheader("Recommendations")
    recommended_engines = analysis.get('recommended_engines', [])
    if recommended_engines:
        st.success(f"**Recommended:** {recommended_engines[0]}")
        if len(recommended_engines) > 1:
            st.info(f"Alternatives: {', '.join(recommended_engines[1:3])}")
    
    # Full report
    with st.expander("Detailed Report"):
        st.text(results['report'])


def batch_processing_page():
    """Enhanced batch processing interface."""
    st.header("Batch Processing")
    st.markdown("Process multiple images at once with advanced options")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        key="batch_upload"
    )
    
    if uploaded_files:
        st.write(f"Uploaded {len(uploaded_files)} files")
        
        # Batch settings
        with st.expander("Batch Settings", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                batch_engine = st.selectbox(
                    "Engine for all images:",
                    ["Hybrid (Auto)", "Centerline", "Contour", "Potrace"],
                    key="batch_engine"
                )
                
                max_workers = st.slider(
                    "Parallel Workers:", 1, 8, 4,
                    help="Number of images to process simultaneously"
                )
            
            with col2:
                export_format = st.selectbox(
                    "Export format:",
                    ["SVG Package", "CSV (metrics only)", "JSON (paths)", "Complete Package"],
                    key="batch_format"
                )
                
                # Preset configurations
                config_manager = BatchConfigManager()
                presets = config_manager.get_preset_configs()
                
                preset_choice = st.selectbox(
                    "Configuration Preset:",
                    ["Custom"] + list(presets.keys()),
                    help="Use predefined settings for common use cases"
                )
        
        if st.button("Process Batch"):
            # Prepare batch processor
            batch_processor = BatchProcessor(max_workers=max_workers)
            
            # Get configuration
            if preset_choice != "Custom" and preset_choice in presets:
                batch_config = presets[preset_choice]
                st.info(f"Using preset: {batch_config['description']}")
            else:
                batch_config = {
                    "engine": batch_engine.lower().replace(" (auto)", "").replace("hybrid", "hybrid"),
                    "params": {'invert': True, 'threshold': 127}
                }
            
            # Process batch with progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Convert uploaded files to temporary files
            temp_paths = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_paths.append(Path(tmp.name))
            
            def progress_callback(current, total, filename):
                progress_bar.progress(current / total)
                status_text.text(f"Processing {filename} ({current}/{total})")
            
            # Process using BatchProcessor
            engine = create_engine(batch_engine, batch_config.get("params", {}))
            
            with st.spinner("Processing batch..."):
                batch_results = batch_processor.process_batch(
                    temp_paths,
                    engine,
                    export_format=export_format.lower().replace(" ", "_"),
                    progress_callback=progress_callback
                )
            
            # Clean up temporary files
            for temp_path in temp_paths:
                temp_path.unlink()
            
            status_text.text("Processing complete!")
            
            # Display enhanced batch results
            display_enhanced_batch_results(batch_results, export_format)


def display_enhanced_batch_results(batch_results, export_format):
    """Display enhanced batch processing results with visualizations."""
    st.subheader("Batch Processing Results")
    
    summary = batch_results['summary']
    results = batch_results['results']
    
    # Summary metrics with enhanced display
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Success Rate", f"{summary['successful']}/{summary['total_images']}", 
                 f"{summary['successful']/summary['total_images']:.1%}")
    with col2:
        st.metric("Total Paths", summary['total_paths'])
    with col3:
        st.metric("Total Time", f"{summary['total_time']:.2f}s")
    with col4:
        st.metric("Avg per Image", f"{summary['avg_time_per_image']:.2f}s")
    
    # Enhanced visualizations using PathVisualizer
    visualizer = PathVisualizer()
    batch_figures = visualizer.create_batch_summary_charts(batch_results)
    
    if batch_figures:
        st.subheader("📊 Batch Analysis")
        
        for i, fig in enumerate(batch_figures):
            st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results table
    st.subheader("📋 Detailed Results")
    df_data = []
    for result in results:
        metrics = result.get('metrics', {})
        df_data.append({
            'Filename': result.get('filename', 'Unknown'),
            'Success': '✅' if result.get('success', False) else '❌',
            'Paths': metrics.get('num_paths', 0),
            'Points': metrics.get('total_points', 0),
            'Length': f"{metrics.get('total_length', 0):.1f}px",
            'Time': f"{metrics.get('processing_time', 0):.3f}s",
            'Efficiency': f"{metrics.get('efficiency', 0):.2f}",
            'Error': result.get('error', '')
        })
    
    df = pd.DataFrame(df_data)
    st.dataframe(df, use_container_width=True)
    
    # Enhanced export options
    st.subheader("📦 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'svg_zip' in batch_results:
            st.download_button(
                label="📄 Download SVG Package",
                data=batch_results['svg_zip'],
                file_name="batch_svg_export.zip",
                mime="application/zip"
            )
    
    with col2:
        if 'csv_data' in batch_results:
            st.download_button(
                label="📊 Download Metrics CSV",
                data=batch_results['csv_data'],
                file_name="batch_metrics.csv",
                mime="text/csv"
            )
        else:
            # Generate CSV from current data
            csv_data = df.to_csv(index=False)
            st.download_button(
                label="📊 Download Results CSV",
                data=csv_data,
                file_name="batch_results.csv",
                mime="text/csv"
            )
    
    with col3:
        # Generate comprehensive report
        if st.button("📋 Generate Report"):
            from utils.batch_processor import BatchAnalyzer
            
            analyzer = BatchAnalyzer()
            analysis = analyzer.analyze_batch_results(batch_results)
            report = analyzer.generate_batch_report(batch_results, analysis)
            
            st.download_button(
                label="📋 Download Report",
                data=report,
                file_name="batch_processing_report.txt",
                mime="text/plain"
            )
    
    # Quality insights
    if summary['successful'] > 0:
        with st.expander("🔍 Quality Insights", expanded=False):
            successful_results = [r for r in results if r.get('success', False)]
            
            if successful_results:
                # Calculate quality statistics
                efficiencies = [r['metrics'].get('efficiency', 0) for r in successful_results]
                path_counts = [r['metrics'].get('num_paths', 0) for r in successful_results]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Avg Efficiency", f"{np.mean(efficiencies):.2f}")
                    st.metric("Avg Paths/Image", f"{np.mean(path_counts):.1f}")
                
                with col2:
                    st.metric("Best Efficiency", f"{np.max(efficiencies):.2f}")
                    st.metric("Most Paths", f"{np.max(path_counts)}")


def create_export_package(svg_content, paths, metrics, quality_analysis):
    """Create a comprehensive export package as ZIP."""
    import zipfile
    import json
    from io import BytesIO
    
    zip_buffer = BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add SVG file
        zip_file.writestr('traced_image.svg', svg_content)
        
        # Add JSON paths
        paths_data = {
            "metadata": {
                "num_paths": len(paths),
                "total_points": sum(len(path) for path in paths),
                "export_timestamp": time.time()
            },
            "paths": [{"path_id": i, "points": path} for i, path in enumerate(paths)],
            "metrics": metrics,
            "quality_analysis": quality_analysis
        }
        zip_file.writestr('traced_paths.json', json.dumps(paths_data, indent=2))
        
        # Add metrics CSV
        combined_metrics = {**metrics, **quality_analysis}
        metrics_df = pd.DataFrame([combined_metrics])
        zip_file.writestr('metrics.csv', metrics_df.to_csv(index=False))
        
        # Add quality report
        quality_analyzer = QualityAnalyzer()
        quality_report = quality_analyzer.create_quality_report(quality_analysis)
        zip_file.writestr('quality_report.txt', quality_report)
    
    zip_buffer.seek(0)
    return zip_buffer.read()


def help_page():
    """Help and documentation page."""
    st.header("Help & Documentation")
    
    st.markdown("""
    ## OptiTrace Interactive Interface
    
    ### Getting Started
    1. **Upload an image** in the Interactive Tracing page
    2. **Select a tracing engine** or use Hybrid for automatic selection
    3. **Adjust parameters** in real-time to optimize results
    4. **Download** your vectorized SVG file
    
    ### Tracing Engines
    
    #### Hybrid (Auto) - Recommended
    - Automatically analyzes your image and selects the best engine
    - Perfect for beginners and varied artwork types
    
    #### Centerline
    - Ideal for **line art** and **sketches**
    - Converts thick lines to centerline vectors
    - Best for pen plotting single-stroke paths
    
    #### Contour
    - Perfect for **filled shapes** and **outlines**
    - Traces shape boundaries and contours
    - Great for logos and geometric artwork
    
    #### Potrace
    - Excellent for **smooth curves** and **filled areas**
    - Produces highly optimized vector paths
    - Best for artistic illustrations
    
    ### Parameter Tuning Tips
    
    - **Smoothing**: Higher values = smoother but less detailed
    - **Min Path Length**: Filter out small noise artifacts
    - **Simplification**: Reduce path complexity for pen plotting
    - **Invert**: Enable for black lines on white background
    
    ### For Best Results
    
    1. **High contrast images** work best
    2. **Clean artwork** with minimal noise
    3. **Appropriate resolution** (not too small or too large)
    4. Use **Engine Comparison** to find optimal settings
    
    ### Troubleshooting
    
    - **No paths traced**: Try lowering Min Path Length or adjusting threshold
    - **Too many small paths**: Increase Min Path Length and Min Contour Area
    - **Jagged results**: Increase Smoothing or Simplification values
    - **Missing details**: Decrease Smoothing and Simplification
    """)


if __name__ == "__main__":
    main()