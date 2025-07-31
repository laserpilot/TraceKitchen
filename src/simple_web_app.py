"""Simplified Streamlit web interface for OptiTrace - compatible with older Plotly versions."""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import tempfile
import io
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

try:
    from engines.potrace import PotraceEngine
    POTRACE_AVAILABLE = True
except ImportError:
    POTRACE_AVAILABLE = False

def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="OptiTrace - Simple Interface",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 OptiTrace - Image Vectorization")
    st.markdown("*Multi-engine image vectorization for pen plotting*")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Interactive Tracing", "Engine Comparison", "Help"]
    )
    
    if page == "Interactive Tracing":
        interactive_tracing_page()
    elif page == "Engine Comparison":
        engine_comparison_page()
    elif page == "Help":
        help_page()

def interactive_tracing_page():
    """Interactive tracing with simplified interface."""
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
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.info(f"Size: {image.size[0]} × {image.size[1]} pixels")
        
        with col2:
            st.subheader("Vectorization Settings")
            
            # Engine selection
            engine_options = ["Hybrid (Auto)", "Centerline", "Contour"]
            if POTRACE_AVAILABLE:
                engine_options.append("Potrace")
            
            selected_engine = st.selectbox("Tracing Engine:", engine_options)
            
            # Artboard Settings
            with st.expander("📐 Artboard Settings", expanded=True):
                artboard_presets = {
                    "A3 Landscape (420×297mm)": (420, 297),
                    "A4 Portrait (210×297mm)": (210, 297), 
                    "A4 Landscape (297×210mm)": (297, 210),
                    "A3 Portrait (297×420mm)": (297, 420),
                    "Custom": None
                }
                
                preset_choice = st.selectbox("Artboard Preset:", list(artboard_presets.keys()))
                
                if preset_choice == "Custom":
                    col_w, col_h = st.columns(2)
                    with col_w:
                        canvas_width = st.number_input("Width (mm):", value=420, min_value=50, max_value=1000)
                    with col_h:
                        canvas_height = st.number_input("Height (mm):", value=297, min_value=50, max_value=1000)
                else:
                    canvas_width, canvas_height = artboard_presets[preset_choice]
                    st.info(f"Artboard: {canvas_width}mm × {canvas_height}mm")
                
                stroke_width = st.number_input("Stroke Width (mm):", value=0.5, min_value=0.1, max_value=5.0, step=0.1)
                
                # Scaling options
                scaling_mode = st.selectbox(
                    "Scaling Mode:",
                    ["Fit to artboard (maintain aspect)", "Fill artboard (may crop)", "Center without scaling"],
                    help="How to fit the traced paths to the artboard"
                )
            
            # Parameters
            with st.expander("⚙️ Engine Parameters", expanded=True):
                params = get_engine_parameters(selected_engine)
                
                # Add artboard settings to params
                params['canvas_width'] = canvas_width
                params['canvas_height'] = canvas_height
                params['stroke_width'] = stroke_width
                params['scaling_mode'] = scaling_mode
            
            # Trace button
            if st.button("🚀 Trace Image", type="primary"):
                with st.spinner("Tracing..."):
                    traced_paths, metrics, svg_content = trace_image(
                        image_array, selected_engine, params
                    )
                
                if traced_paths:
                    st.success(f"✅ Successfully traced {len(traced_paths)} paths!")
                    
                    # Display metrics
                    display_simple_metrics(metrics)
                    
                    # Display SVG preview with better rendering
                    if svg_content:
                        st.subheader("SVG Preview")
                        
                        # Create a more reliable preview
                        preview_html = f"""
                        <div style="border: 1px solid #ddd; padding: 10px; background: white; text-align: center;">
                            {svg_content}
                        </div>
                        """
                        st.components.v1.html(preview_html, height=500, scrolling=True)
                        
                        # Alternative: Show as image if SVG rendering fails
                        try:
                            import base64
                            svg_bytes = svg_content.encode('utf-8')
                            svg_b64 = base64.b64encode(svg_bytes).decode('utf-8')
                            
                            st.markdown("**Alternative Preview:**")
                            st.markdown(f'<img src="data:image/svg+xml;base64,{svg_b64}" style="max-width: 100%; border: 1px solid #ddd;">', unsafe_allow_html=True)
                        except Exception as e:
                            st.warning(f"SVG preview may not display correctly. Download the SVG to view properly.")
                    
                    # Export options
                    export_section(svg_content, traced_paths, metrics)
                else:
                    st.error("❌ No paths were traced. Try adjusting the parameters.")

def get_engine_parameters(engine_name):
    """Get parameter controls for the selected engine."""
    params = {}
    
    if engine_name == "Hybrid (Auto)":
        params['selection_mode'] = st.selectbox(
            "Selection Mode:", 
            ["auto", "best_quality", "fastest"],
            help="How to select the best engine"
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
            ["minority", "majority", "black", "white"],
            help="How to resolve path direction ambiguities"
        )
        params['turdsize'] = st.slider(
            "Noise Suppression:", 0, 10, 2,
            help="Suppress speckles of up to this size"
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
        
        # Generate SVG with artboard settings
        scaling_mode_map = {
            'Fit to artboard (maintain aspect)': 'fit',
            'Fill artboard (may crop)': 'fill', 
            'Center without scaling': 'center'
        }
        
        svg_content = generate_svg(
            paths,
            canvas_width=params.get('canvas_width', 420),
            canvas_height=params.get('canvas_height', 297), 
            stroke_width=params.get('stroke_width', 0.5),
            scaling_mode=scaling_mode_map.get(params.get('scaling_mode', 'Fit to artboard (maintain aspect)'), 'fit')
        )
        
        return paths, metrics, svg_content
        
    except Exception as e:
        st.error(f"Error during tracing: {str(e)}")
        return [], {}, ""

def create_engine(engine_name, params):
    """Create engine instance with parameters."""
    if engine_name == "Hybrid (Auto)":
        return HybridEngine(
            selection_mode=params.get('selection_mode', 'auto')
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
        try:
            return PotraceEngine(
                turnpolicy=params.get('turnpolicy', 'minority'),
                turdsize=params.get('turdsize', 2)
            )
        except Exception as e:
            st.error(f"Potrace engine error: {e}")
            st.info("Falling back to Centerline engine")
            return CenterlineEngine()
    else:
        return CenterlineEngine()

def generate_svg(paths, canvas_width=420, canvas_height=297, stroke_width=0.5, scaling_mode="Fit to artboard (maintain aspect)"):
    """Generate SVG content from paths with proper artboard sizing."""
    if not paths:
        return ""
    
    # Create SVG exporter with specified artboard size
    exporter = SVGExporter(width=canvas_width, height=canvas_height)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
        # Export with scaling and stroke width
        try:
            exporter.export_paths(
                paths, 
                tmp.name, 
                stroke_width=stroke_width,
                scaling_mode=scaling_mode
            )
        except TypeError:
            # Fallback if SVGExporter doesn't support scaling_mode parameter
            exporter.export_paths(paths, tmp.name, stroke_width=stroke_width)
        
        tmp_path = tmp.name
    
    # Read SVG content
    try:
        with open(tmp_path, 'r') as f:
            svg_content = f.read()
        Path(tmp_path).unlink()  # Clean up
        return svg_content
    except Exception as e:
        st.error(f"Error generating SVG: {e}")
        return ""

def display_simple_metrics(metrics):
    """Display simple metrics without complex charts."""
    if metrics.get('num_paths', 0) > 0:
        st.subheader("📊 Tracing Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Paths", metrics['num_paths'])
        
        with col2:
            st.metric("Points", metrics['total_points'])
        
        with col3:
            st.metric("Length", f"{metrics['total_length']:.1f}px")
        
        with col4:
            st.metric("Time", f"{metrics['processing_time']:.3f}s")
        
        # Simple text-based efficiency display
        efficiency = metrics.get('efficiency', 0)
        if efficiency > 3:
            st.success(f"🟢 High efficiency: {efficiency:.2f} points/pixel")
        elif efficiency > 1:
            st.info(f"🟡 Good efficiency: {efficiency:.2f} points/pixel")
        else:
            st.warning(f"🟠 Low efficiency: {efficiency:.2f} points/pixel")

def export_section(svg_content, paths, metrics):
    """Simple export options section."""
    if svg_content and paths:
        st.subheader("📥 Export Options")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # SVG download with artboard info
            canvas_w = st.session_state.get('canvas_width', 420)
            canvas_h = st.session_state.get('canvas_height', 297)
            filename = f"traced_image_{int(canvas_w)}x{int(canvas_h)}mm.svg"
            st.download_button(
                label="📄 Download SVG",
                data=svg_content,
                file_name=filename,
                mime="image/svg+xml"
            )
            
            # Show SVG info
            if svg_content:
                svg_size = len(svg_content)
                st.caption(f"File size: {svg_size:,} bytes")
                st.caption(f"Artboard: {int(canvas_w)}mm × {int(canvas_h)}mm")
        
        with col2:
            # Metrics CSV download
            metrics_df = pd.DataFrame([metrics])
            csv_data = metrics_df.to_csv(index=False)
            st.download_button(
                label="📊 Download Metrics",
                data=csv_data,
                file_name="tracing_metrics.csv",
                mime="text/csv"
            )
        
        with col3:
            # JSON paths download
            paths_data = {
                "metadata": {
                    "num_paths": len(paths),
                    "total_points": sum(len(path) for path in paths),
                    "export_timestamp": time.time()
                },
                "paths": [{"path_id": i, "points": path} for i, path in enumerate(paths)]
            }
            json_data = json.dumps(paths_data, indent=2)
            st.download_button(
                label="🔗 Download Paths JSON",
                data=json_data,
                file_name="traced_paths.json",
                mime="application/json"
            )

def engine_comparison_page():
    """Simple engine comparison page."""
    st.header("🔍 Engine Comparison")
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
        
        if st.button("🏁 Run Comparison"):
            with st.spinner("Comparing engines..."):
                results = compare_engines(image_array)
            
            if results:
                display_comparison_results(results)

def compare_engines(image_array):
    """Compare available engines."""
    try:
        # Preprocess image
        preprocessor = ImagePreprocessor()
        binary_image = preprocessor.prepare_for_tracing(image_array, invert=True)
        
        # Create engines to test
        engines = {
            "Centerline": CenterlineEngine(),
            "Contour": ContourEngine(),
            "Hybrid": HybridEngine()
        }
        
        if POTRACE_AVAILABLE:
            engines["Potrace"] = PotraceEngine()
        
        results = {}
        
        for name, engine in engines.items():
            try:
                start_time = time.time()
                paths = engine.trace(binary_image)
                processing_time = time.time() - start_time
                
                total_points = sum(len(path) for path in paths)
                total_length = 0.0
                for path in paths:
                    if len(path) < 2:
                        continue
                    for i in range(1, len(path)):
                        dx = path[i][0] - path[i-1][0]
                        dy = path[i][1] - path[i-1][1]
                        total_length += np.sqrt(dx*dx + dy*dy)
                
                results[name] = {
                    'paths': len(paths),
                    'points': total_points,
                    'length': total_length,
                    'time': processing_time,
                    'efficiency': total_points / total_length if total_length > 0 else 0
                }
            except Exception as e:
                results[name] = {
                    'error': str(e),
                    'paths': 0,
                    'points': 0,
                    'length': 0,
                    'time': 0,
                    'efficiency': 0
                }
        
        return results
        
    except Exception as e:
        st.error(f"Error during comparison: {str(e)}")
        return None

def display_comparison_results(results):
    """Display simple comparison results."""
    st.subheader("📊 Comparison Results")
    
    # Create DataFrame
    df_data = []
    for engine_name, metrics in results.items():
        if 'error' in metrics:
            df_data.append({
                'Engine': engine_name,
                'Status': f"❌ Error: {metrics['error'][:50]}...",
                'Paths': 0,
                'Points': 0,
                'Time (s)': 0,
                'Efficiency': 0
            })
        else:
            df_data.append({
                'Engine': engine_name,
                'Status': "✅ Success",
                'Paths': metrics['paths'],
                'Points': metrics['points'],
                'Time (s)': f"{metrics['time']:.3f}",
                'Efficiency': f"{metrics['efficiency']:.2f}"
            })
    
    df = pd.DataFrame(df_data)
    st.dataframe(df, use_container_width=True)
    
    # Find best performing engine
    successful_results = {k: v for k, v in results.items() if 'error' not in v and v['paths'] > 0}
    if successful_results:
        # Sort by combined score (more paths + better efficiency - processing time)
        best_engine = max(successful_results.items(), 
                         key=lambda x: x[1]['paths'] * x[1]['efficiency'] - x[1]['time'])
        
        st.success(f"🏆 **Recommended Engine:** {best_engine[0]}")
        st.info(f"Found {best_engine[1]['paths']} paths in {best_engine[1]['time']:.3f}s with efficiency {best_engine[1]['efficiency']:.2f}")

def help_page():
    """Help and documentation page."""
    st.header("❓ Help & Documentation")
    
    st.markdown("""
    ## 🎨 OptiTrace Simple Interface
    
    ### Getting Started
    1. **Upload an image** in the Interactive Tracing page
    2. **Select a tracing engine** or use Hybrid for automatic selection
    3. **Adjust parameters** to optimize results
    4. **Click "Trace Image"** to process
    5. **Download** your vectorized SVG file
    
    ### 🔧 Tracing Engines
    
    **Hybrid (Auto)** - Recommended for beginners
    - Automatically analyzes image and selects best engine
    - Perfect for varied artwork types
    
    **Centerline** - Best for line art
    - Ideal for sketches and drawings
    - Converts thick lines to centerline vectors
    
    **Contour** - Best for filled shapes
    - Perfect for logos and geometric artwork
    - Traces shape boundaries and outlines
    
    **Potrace** - Best for smooth curves
    - Excellent for artistic illustrations
    - Produces highly optimized vector paths
    
    ### 💡 Tips for Best Results
    
    - Use **high contrast images** with clean lines
    - Start with **Hybrid engine** for automatic optimization
    - Adjust **smoothing** for noise reduction
    - Increase **min path length** to filter small artifacts
    - Use **simplification** to reduce path complexity
    
    ### 🚨 Troubleshooting
    
    - **No paths traced**: Lower min path length or adjust threshold
    - **Too many small paths**: Increase min path length
    - **Jagged results**: Increase smoothing or simplification
    - **Missing details**: Decrease smoothing and simplification
    
    ### 📄 Export Formats
    
    - **SVG**: Vector graphics for pen plotters
    - **CSV**: Metrics and statistics
    - **JSON**: Raw path data for further processing
    """)

if __name__ == "__main__":
    main()