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
import cv2
import logging
import traceback

# Import OptiTrace modules
from preprocessing.image_prep import ImagePreprocessor, AdvancedImagePreprocessor
from engines.centerline import CenterlineEngine
from engines.enhanced_centerline import EnhancedCenterlineEngine
from engines.contour import ContourEngine
from engines.hybrid import HybridEngine
from engines.weighted_centerline import WeightedCenterlineEngine
from utils.svg_export import SVGExporter
from utils.engine_comparison import EngineComparator
from utils.visualization import PathVisualizer, QualityAnalyzer
from utils.quality_analyzer import AdvancedQualityAnalyzer
from utils.batch_processor import BatchProcessor, BatchConfigManager
from utils.visual_pipeline import VisualPipelineProcessor
from utils.parameter_manager import ParameterManager
from utils.advanced_algorithms import CenterlineTracer, AlgorithmBenchmark

try:
    from engines.potrace import PotraceEngine
    POTRACE_AVAILABLE = True
except ImportError:
    POTRACE_AVAILABLE = False

try:
    from engines.autotrace import AutotraceEngine
    AUTOTRACE_AVAILABLE = True
except ImportError:
    AUTOTRACE_AVAILABLE = False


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
        ["Interactive Tracing", "Pipeline Editor", "Engine Comparison", "Batch Processing", "Help"]
    )
    
    if page == "Interactive Tracing":
        interactive_tracing_page()
    elif page == "Pipeline Editor":
        pipeline_editor_page()
    elif page == "Engine Comparison":
        engine_comparison_page()
    elif page == "Batch Processing":
        batch_processing_page()
    elif page == "Help":
        help_page()


def interactive_tracing_page():
    """Interactive tracing with real-time parameter adjustment."""
    st.sidebar.title("Controls")
    ui_mode = st.sidebar.radio("UI Mode", ["Simple", "Advanced"], help="Switch between simple and advanced controls.")

    st.header("Interactive Tracing")
    
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload your artwork for vectorization"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Original Image")
            st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px;">', unsafe_allow_html=True)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.info(f"Size: {image.size[0]} × {image.size[1]} pixels")

        # Engine selection
        engine_options = ["Hybrid (Auto)", "Enhanced Centerline", "Centerline", "Contour"]
        if POTRACE_AVAILABLE:
            engine_options.append("Potrace")
        if AUTOTRACE_AVAILABLE:
            engine_options.append("Autotrace")
        
        selected_engine = st.sidebar.selectbox("Tracing Engine:", engine_options, key="main_engine_selector")

        # Get parameters based on UI mode
        if ui_mode == "Advanced":
            params = get_advanced_parameters(selected_engine)
        else:
            params = get_simple_parameters()

        # Preprocessing and preview
        with col2:
            st.subheader("Preprocessing Preview")
            st.info("💡 **Expected Result**: White lines on BLACK background (what tracers need)")
            
            with st.spinner("🔄 Preprocessing image..."):
                binary_image = preprocess_image_for_preview(image_array, params)
            
            st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px;">', unsafe_allow_html=True)
            st.image(binary_image, caption="Preprocessed Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Show preprocessing stats with clear guidance
            if binary_image is not None:
                foreground_pixels = np.sum(binary_image > 127)
                total_pixels = binary_image.size
                fg_percent = (foreground_pixels / total_pixels) * 100
                
                # Clear guidance based on foreground percentage
                if fg_percent > 50:
                    st.error(f"❌ {fg_percent:.1f}% foreground - This will trace the BACKGROUND, not your lines!")
                    st.error("🔧 **Fix**: Enable 'Invert Image' to make lines white on black background")
                elif fg_percent < 1:
                    st.warning(f"⚠️ {fg_percent:.1f}% foreground - Very few pixels to trace")
                    st.info("💡 Try lowering threshold or checking if inversion is needed")
                else:
                    st.success(f"✅ {fg_percent:.1f}% foreground - Good ratio for line art!")
                
                st.caption(f"📊 Foreground: {foreground_pixels:,} pixels ({fg_percent:.1f}%)")
            
            enlarge_preview = st.checkbox("Enlarge Preview")

        if enlarge_preview:
            st.subheader("Enlarged Preprocessing Preview")
            st.image(binary_image, use_container_width=True)

        with col3:
            st.subheader("Vectorized Preview")
            
            # Enhanced processing controls
            st.sidebar.subheader("🎛️ Processing Controls")
            processing_mode = st.sidebar.radio(
                "Processing Mode:",
                ["🔄 Auto (on parameter change)", "✋ Manual (button only)", "⚡ Preview (fast/lower quality)"],
                index=0,
                help="Choose when to re-process the image"
            )
            
            # Process based on mode
            should_process = False
            
            if "Auto" in processing_mode:
                should_process = True
                st.sidebar.success("🔄 Auto-processing enabled")
            elif "Manual" in processing_mode:
                if st.sidebar.button("🚀 Process Now", type="primary"):
                    should_process = True
                st.sidebar.info("✋ Manual processing mode")
            elif "Preview" in processing_mode:
                if st.sidebar.button("⚡ Quick Preview", type="secondary"):
                    should_process = True
                    # Modify params for faster processing
                    params['quick_preview'] = True
                st.sidebar.warning("⚡ Preview mode (reduced quality)")
            
            # Add complexity warning
            if binary_image is not None:
                complexity_warning = analyze_image_complexity(binary_image)
                if complexity_warning:
                    st.sidebar.warning(complexity_warning)
            
            if should_process:
                with st.spinner("Tracing..."):
                    traced_paths, metrics, svg_content = trace_image(
                        binary_image, selected_engine, params
                    )
                
                if traced_paths:
                    st.session_state['traced_paths'] = traced_paths
                    st.session_state['metrics'] = metrics
                    st.session_state['svg_content'] = svg_content
                    st.session_state['original_image'] = image
                    st.session_state['binary_image'] = binary_image
                else:
                    st.error("No paths were traced. Try adjusting the parameters.")

        # Enhanced display section with comparison views
        if 'traced_paths' in st.session_state and st.session_state.get('traced_paths'):
            # Generate SVG with current stroke width from the enhanced preview UI
            display_enhanced_preview(
                st.session_state['traced_paths'],  # Pass paths instead of svg_content
                st.session_state.get('original_image'),
                st.session_state.get('binary_image')
            )

        if 'traced_paths' in st.session_state:
            export_section(st.session_state['svg_content'], st.session_state['traced_paths'], st.session_state['metrics'])

def preprocess_image_for_preview(image_array, params):
    """Preprocess the image for preview based on UI parameters."""
    try:
        preprocessor = ImagePreprocessor()
        
        # Debug original image
        st.info(f"🖼️ Processing image: {image_array.shape}, dtype: {image_array.dtype}")
        
        # Convert to grayscale with better error handling
        if len(image_array.shape) == 3 and image_array.shape[2] == 4: # RGBA
            st.info("🌈 Converting RGBA to grayscale with white background")
            # Handle transparency
            img = Image.fromarray(image_array.astype(np.uint8))
            # Create a white background image
            background = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == 'RGBA':
                background.paste(img, mask=img.split()[3]) # 3 is the alpha channel
            else:
                background.paste(img)
            gray = background.convert('L')
            gray = np.array(gray)
        elif len(image_array.shape) == 3: # RGB
            st.info("🌈 Converting RGB to grayscale")
            img = Image.fromarray(image_array.astype(np.uint8))
            gray = img.convert('L')
            gray = np.array(gray)
        else: # Already grayscale
            st.info("⬜ Already grayscale")
            gray = image_array.astype(np.uint8) if image_array.dtype != np.uint8 else image_array
        
        st.success(f"✅ Grayscale conversion complete: {gray.shape}, range: {gray.min()}-{gray.max()}")

        # Apply thresholding with validation
        auto_method = params.get('auto_threshold_method', 'None')
        threshold_val = params.get('threshold', 127)
        
        if auto_method != 'None' and hasattr(cv2, f"THRESH_{auto_method.upper()}"):
            st.info(f"🎯 Applying auto threshold: {auto_method}")
            thresh_type = cv2.THRESH_BINARY + getattr(cv2, f"THRESH_{auto_method.upper()}")
            _, binary = cv2.threshold(gray, 0, 255, thresh_type)
        else:
            st.info(f"🎯 Applying manual threshold: {threshold_val}")
            _, binary = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
        
        st.success(f"✅ Thresholding complete: {np.sum(binary > 0)} foreground pixels")

        # Apply inversion if requested
        if params.get('invert', True):
            st.info("🔄 Inverting image (black becomes white)")
            binary = 255 - binary
            st.success(f"✅ Inversion complete: {np.sum(binary > 0)} foreground pixels after inversion")

        # Apply cleaning if requested
        if params.get('clean_image', False):
            st.info("🧹 Applying image cleaning...")
            original_pixels = np.sum(binary > 0)
            binary = preprocessor.clean_image(
                binary,
                remove_noise=params.get('remove_noise', True),
                fill_gaps=params.get('fill_gaps', True),
                noise_kernel_size=params.get('noise_kernel_size', 3),
                gap_kernel_size=params.get('gap_kernel_size', 3)
            )
            cleaned_pixels = np.sum(binary > 0)
            st.success(f"✅ Cleaning complete: {original_pixels} -> {cleaned_pixels} pixels")
        
        # Final validation
        if binary is None:
            st.error("❌ Binary image is None after preprocessing")
            return np.zeros((100, 100), dtype=np.uint8)
        
        if np.sum(binary > 0) == 0:
            st.warning("⚠️ No foreground pixels found after preprocessing")
        
        return binary.astype(np.uint8)
        
    except Exception as e:
        st.error(f"❌ Error in preprocessing: {str(e)}")
        st.error(f"📋 Traceback: {traceback.format_exc()}")
        # Return a fallback binary image
        return np.zeros((100, 100), dtype=np.uint8)

def get_simple_parameters():
    """Get parameter controls for the simple UI."""
    params = {}
    st.sidebar.subheader("Preprocessing")
    params['invert'] = st.sidebar.checkbox(
        "✅ Invert Image (for black lines on white)", value=True,
        help="ENABLE this for black-on-white artwork to make lines traceable", key="simple_invert"
    )
    params['auto_threshold_method'] = 'None' # Force manual threshold in simple mode
    params['threshold'] = st.sidebar.slider(
        "Binary Threshold:", 0, 255, 127,
        help="Threshold for black/white conversion", key="simple_threshold"
    )
    return params

def get_advanced_parameters(selected_engine):
    """Get parameter controls for the advanced UI."""
    params = {}
    
    st.sidebar.subheader("Advanced Preprocessing")
    params['invert'] = st.sidebar.checkbox(
        "✅ Invert Image (for black lines on white)", value=True,
        help="ENABLE this for black-on-white artwork to make lines traceable", key="adv_invert"
    )
    params['auto_threshold_method'] = st.sidebar.selectbox(
        "Auto Threshold Method",
        ['None', 'OTSU'],
        help="Use automatic thresholding or manual slider.", key="adv_auto_thresh"
    )
    if params['auto_threshold_method'] == 'None':
        params['threshold'] = st.sidebar.slider("Manual Threshold", 0, 255, 127, key="adv_manual_thresh")

    params['clean_image'] = st.sidebar.checkbox("Clean Image", value=False, key="adv_clean")
    if params['clean_image']:
        params['remove_noise'] = st.sidebar.checkbox("Remove Noise", value=True, key="adv_noise")
        params['noise_kernel_size'] = st.sidebar.slider("Noise Kernel Size", 1, 11, 3, step=2, key="adv_noise_kernel")
        params['fill_gaps'] = st.sidebar.checkbox("Fill Gaps", value=True, key="adv_gaps")
        params['gap_kernel_size'] = st.sidebar.slider("Gap Kernel Size", 1, 11, 3, step=2, key="adv_gap_kernel")

    st.sidebar.subheader("Engine Parameters")
    params['selected_engine'] = selected_engine

    if selected_engine == "Hybrid (Auto)":
        params['selection_mode'] = st.sidebar.selectbox(
            "Selection Mode:", 
            ["auto", "best_quality", "fastest", "compare_all"],
            help="How to select the best engine", key="adv_hybrid_mode"
        )
        params['quality_threshold'] = st.sidebar.slider(
            "Quality Threshold:", 0.0, 1.0, 0.7, 0.1,
            help="Minimum quality score to accept", key="adv_hybrid_qual"
        )
        
    elif selected_engine == "Enhanced Centerline":
        st.sidebar.subheader("🚀 Enhanced Features")
        params['use_multi_threshold'] = st.sidebar.checkbox(
            "Multi-threshold Optimization", value=True,
            help="Test multiple thresholds and select best result", key="adv_multi_thresh"
        )
        
        if params['use_multi_threshold']:
            col1, col2 = st.sidebar.columns(2)
            with col1:
                threshold_min = st.number_input("Min Threshold", 10, 200, 50, key="adv_thresh_min")
            with col2:
                threshold_max = st.number_input("Max Threshold", 50, 250, 200, key="adv_thresh_max")
            params['threshold_range'] = (threshold_min, threshold_max)
            params['threshold_steps'] = st.sidebar.slider("Threshold Steps", 3, 15, 8, key="adv_thresh_steps")
        
        params['enhance_contrast'] = st.sidebar.checkbox("Auto Contrast", value=True, key="adv_contrast")
        params['equalize_illumination'] = st.sidebar.checkbox("Equalize Illumination", value=True, key="adv_illum")
        params['apply_median_filter'] = st.sidebar.checkbox("Median Filter", value=True, key="adv_median")
        
        # Standard parameters
        params['smoothing_sigma'] = st.sidebar.slider(
            "Smoothing:", 0.0, 3.0, 0.8, 0.1,
            help="Gaussian smoothing before processing", key="adv_enh_smoothing"
        )
        params['min_path_length'] = st.sidebar.slider(
            "Min Path Length:", 1, 50, 10,
            help="Minimum path length in pixels", key="adv_enh_min_len"
        )
        params['douglas_peucker_epsilon'] = st.sidebar.slider(
            "Simplification:", 0.0, 5.0, 1.0, 0.1,
            help="Path simplification tolerance", key="adv_enh_simplify"
        )
        
    elif selected_engine in ["Centerline", "Contour"]:
        params['smoothing_sigma'] = st.sidebar.slider(
            "Smoothing:", 0.0, 3.0, 0.8, 0.1,
            help="Gaussian smoothing before processing", key="adv_smoothing"
        )
        params['min_path_length'] = st.sidebar.slider(
            "Min Path Length:", 1, 50, 10,
            help="Minimum path length in pixels", key="adv_min_len"
        )
        params['douglas_peucker_epsilon'] = st.sidebar.slider(
            "Simplification:", 0.0, 5.0, 1.0, 0.1,
            help="Path simplification tolerance", key="adv_simplify"
        )
        
        if selected_engine == "Centerline":
            params['skeleton_method'] = st.sidebar.selectbox("Skeleton Method", ['skeletonize', 'thin'], key="adv_center_skel")

        if selected_engine == "Contour":
            params['contour_mode'] = st.sidebar.selectbox(
                "Contour Mode:", 
                ["external", "list", "ccomp", "tree"],
                help="Contour detection mode", key="adv_contour_mode"
            )
            params['min_contour_area'] = st.sidebar.slider(
                "Min Area:", 10, 1000, 50,
                help="Minimum contour area in pixels", key="adv_contour_area"
            )
    
    elif selected_engine == "Potrace":
        params['turnpolicy'] = st.sidebar.selectbox(
            "Turn Policy:", 
            ["minority", "majority", "black", "white", "left", "right"],
            help="How to resolve ambiguities in path direction", key="adv_potrace_turn"
        )
        params['turdsize'] = st.sidebar.slider(
            "Noise Suppression:", 0, 10, 2,
            help="Suppress speckles of up to this size", key="adv_potrace_turd"
        )
        params['alphamax'] = st.sidebar.slider(
            "Corner Threshold:", 0.0, 2.0, 1.0, 0.1,
            help="Corner threshold parameter", key="adv_potrace_alpha"
        )
    
    elif selected_engine == "Autotrace":
        params['centerline'] = st.sidebar.checkbox(
            "Centerline Mode", value=True,
            help="Use centerline tracing instead of outline", key="adv_autotrace_centerline"
        )
        params['error_threshold'] = st.sidebar.slider(
            "Error Threshold:", 0.1, 10.0, 2.0, 0.1,
            help="Curve fitting error threshold", key="adv_autotrace_error"
        )
        params['corner_threshold'] = st.sidebar.slider(
            "Corner Threshold:", 0.0, 180.0, 100.0, 5.0,
            help="Corner detection angle threshold", key="adv_autotrace_corner"
        )
        params['despeckle_level'] = st.sidebar.slider(
            "Despeckle Level:", 0, 20, 0,
            help="Noise removal intensity", key="adv_autotrace_despeckle"
        )
        params['filter_iterations'] = st.sidebar.slider(
            "Filter Iterations:", 0, 10, 4,
            help="Number of smoothing iterations", key="adv_autotrace_filter"
        )
        
    return params


def trace_image(binary_image, engine_name, params):
    """Trace image with selected engine and parameters."""
    debug_info = {
        'engine_name': engine_name,
        'image_shape': binary_image.shape if binary_image is not None else None,
        'image_type': type(binary_image).__name__,
        'image_stats': {
            'min': np.min(binary_image) if binary_image is not None else None,
            'max': np.max(binary_image) if binary_image is not None else None,
            'unique_vals': len(np.unique(binary_image)) if binary_image is not None else None
        } if binary_image is not None else None
    }
    
    # Display debug info
    with st.expander("🔍 Debug Information", expanded=False):
        st.json(debug_info)
        if binary_image is not None:
            st.text(f"Image shape: {binary_image.shape}")
            st.text(f"Value range: {np.min(binary_image)} to {np.max(binary_image)}")
            st.text(f"Unique values: {np.unique(binary_image)}")
    
    try:
        st.info(f"🔄 Creating {engine_name} engine...")
        # Create engine
        engine = create_engine(engine_name, params)
        st.success(f"✅ Engine created successfully")
        
        # Trace paths
        st.info(f"🎯 Starting tracing with {engine_name}...")
        start_time = time.time()
        paths = engine.trace(binary_image)
        processing_time = time.time() - start_time
        st.success(f"✅ Tracing completed in {processing_time:.3f}s")
        
        # Calculate metrics with detailed logging
        if paths:
            st.info(f"📊 Found {len(paths)} paths, calculating metrics...")
            total_points = sum(len(path) for path in paths)
            total_length = 0.0
            valid_paths = 0
            
            for i, path in enumerate(paths):
                if len(path) < 2:
                    st.warning(f"⚠️ Path {i} has only {len(path)} points - skipping")
                    continue
                valid_paths += 1
                for j in range(1, len(path)):
                    dx = path[j][0] - path[j-1][0]
                    dy = path[j][1] - path[j-1][1]
                    total_length += np.sqrt(dx*dx + dy*dy)
            
            metrics = {
                'num_paths': len(paths),
                'valid_paths': valid_paths,
                'total_points': total_points,
                'total_length': total_length,
                'avg_path_length': total_length / len(paths) if paths else 0,
                'processing_time': processing_time,
                'efficiency': total_points / total_length if total_length > 0 else 0
            }
            st.success(f"✅ Metrics calculated: {valid_paths} valid paths, {total_points} points")
        else:
            st.error("❌ No paths generated by tracing engine")
            metrics = {
                'num_paths': 0,
                'valid_paths': 0,
                'total_points': 0,
                'total_length': 0.0,
                'avg_path_length': 0.0,
                'processing_time': processing_time,
                'efficiency': 0
            }
        
        # Generate SVG with detailed logging
        st.info("🎨 Generating SVG content...")
        svg_content = generate_svg(paths)
        if svg_content:
            st.success(f"✅ SVG generated ({len(svg_content)} characters)")
        else:
            st.error("❌ Failed to generate SVG content")
        
        return paths, metrics, svg_content
        
    except Exception as e:
        st.error(f"❌ Error during tracing: {str(e)}")
        st.error(f"📋 Traceback: {traceback.format_exc()}")
        return [], {}, ""


def create_engine(engine_name, params):
    """Create engine instance with parameters."""
    if engine_name == "Hybrid (Auto)":
        return HybridEngine(
            selection_mode=params.get('selection_mode', 'auto'),
            quality_threshold=params.get('quality_threshold', 0.7)
        )
    elif engine_name == "Enhanced Centerline":
        return EnhancedCenterlineEngine(
            use_multi_threshold=params.get('use_multi_threshold', True),
            threshold_range=params.get('threshold_range', (50, 200)),
            threshold_steps=params.get('threshold_steps', 8),
            enhance_contrast=params.get('enhance_contrast', True),
            smoothing_sigma=params.get('smoothing_sigma', 0.8),
            min_path_length=params.get('min_path_length', 10),
            douglas_peucker_epsilon=params.get('douglas_peucker_epsilon', 1.0)
        )
    elif engine_name == "Centerline":
        return CenterlineEngine(
            smoothing_sigma=params.get('smoothing_sigma', 0.8),
            min_path_length=params.get('min_path_length', 10),
            douglas_peucker_epsilon=params.get('douglas_peucker_epsilon', 1.0),
            skeleton_method=params.get('skeleton_method', 'skeletonize')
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
    elif engine_name == "Autotrace" and AUTOTRACE_AVAILABLE:
        return AutotraceEngine(
            centerline=params.get('centerline', True),
            error_threshold=params.get('error_threshold', 2.0),
            corner_threshold=params.get('corner_threshold', 100.0),
            despeckle_level=params.get('despeckle_level', 0),
            filter_iterations=params.get('filter_iterations', 4)
        )
    else:
        return CenterlineEngine()


def generate_svg(paths, stroke_width=0.08):
    """Generate SVG content from paths with detailed error handling."""
    if not paths:
        st.warning("⚠️ No paths provided to generate_svg")
        return ""
    
    st.info(f"🎨 Generating SVG from {len(paths)} paths...")
    
    try:
        # Create temporary SVG with validation
        exporter = SVGExporter(width=420, height=297)
        
        # Create temporary file with proper error handling
        with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
            tmp_path = tmp.name
        
        # Export paths with error handling
        try:
            exporter.export_paths(paths, tmp_path, stroke_width=stroke_width)
            st.success(f"✅ SVG exported to temporary file: {tmp_path}")
        except Exception as e:
            st.error(f"❌ Failed to export paths: {str(e)}")
            return ""
        
        # Read SVG content with validation
        try:
            if not Path(tmp_path).exists():
                st.error(f"❌ Temporary SVG file not found: {tmp_path}")
                return ""
            
            file_size = Path(tmp_path).stat().st_size
            st.info(f"📄 Reading SVG file ({file_size} bytes)")
            
            with open(tmp_path, 'r', encoding='utf-8') as f:
                svg_content = f.read()
            
            if not svg_content.strip():
                st.error("❌ SVG file is empty")
                return ""
            
            if not svg_content.startswith('<?xml') and not svg_content.startswith('<svg'):
                st.error("❌ SVG content doesn't appear to be valid XML/SVG")
                st.text(f"First 100 chars: {svg_content[:100]}")
                return ""
            
            # Add a white background to the SVG for better viewing
            if '<svg ' in svg_content:
                svg_content = svg_content.replace('<svg ', '<svg style="background-color:white; border: 1px solid #ccc;" ', 1)
            
            st.success(f"✅ SVG content loaded ({len(svg_content)} characters)")
            
            # Clean up temporary file
            Path(tmp_path).unlink()
            
            return svg_content
            
        except Exception as e:
            st.error(f"❌ Failed to read SVG file: {str(e)}")
            # Clean up on error
            try:
                Path(tmp_path).unlink()
            except:
                pass
            return ""
            
    except Exception as e:
        st.error(f"❌ Error in generate_svg: {str(e)}")
        st.error(f"📋 Traceback: {traceback.format_exc()}")
        return ""


def analyze_image_complexity(binary_image):
    """Analyze image complexity and return processing time warning if needed."""
    if binary_image is None:
        return None
    
    height, width = binary_image.shape
    total_pixels = height * width
    foreground_pixels = np.sum(binary_image > 127)
    
    # Calculate complexity factors
    size_factor = total_pixels / (1000 * 1000)  # Normalize to megapixels
    density_factor = foreground_pixels / total_pixels
    
    # Estimate processing time based on complexity
    estimated_time = size_factor * 2 + density_factor * 10
    
    if estimated_time > 60:  # More than 1 minute
        return f"⚠️ **Complex image detected** - Expected processing: {estimated_time/60:.1f}+ minutes. Consider using Preview mode first."
    elif estimated_time > 15:  # More than 15 seconds
        return f"⏱️ **Moderate complexity** - Expected processing: {estimated_time:.0f}-{estimated_time*2:.0f} seconds."
    elif total_pixels > 2000000:  # Large image
        return f"📏 **Large image** ({width}×{height}) - Processing may take longer."
    
    return None


def display_enhanced_preview(paths, original_image=None, binary_image=None):
    """Display enhanced SVG preview with comparison options."""
    st.markdown("---")
    st.markdown("## 🔍 Enhanced Preview & Comparison")
    
    # Preview size controls
    col_size1, col_size2, col_size3 = st.columns(3)
    with col_size1:
        preview_size = st.selectbox(
            "Preview Size:",
            ["Medium (600px)", "Large (800px)", "Extra Large (1000px)", "Full Width"],
            index=1
        )
    with col_size2:
        comparison_mode = st.selectbox(
            "View Mode:",
            ["SVG Only", "Side-by-Side", "Overlay on Original", "All Engines Comparison"],
            index=1
        )
    with col_size3:
        if comparison_mode == "All Engines Comparison":
            if st.button("🚀 Run All Engines", type="primary"):
                st.session_state['run_multi_engine'] = True
    
    # Add stroke width control for all preview modes
    st.markdown("### 🖊️ Display Settings")
    col_stroke1, col_stroke2 = st.columns(2)
    with col_stroke1:
        preview_stroke_width = st.slider(
            "Preview Stroke Width (mm):",
            min_value=0.01,
            max_value=2.0,
            value=0.08,
            step=0.01,
            help="Controls line thickness in preview and download"
        )
    with col_stroke2:
        st.metric("Current Setting", f"{preview_stroke_width:.2f}mm", 
                 "Applies to both preview and downloads")
    
    # Generate SVG content with current stroke width
    svg_content = generate_svg(paths, stroke_width=preview_stroke_width)
    
    # Get preview height
    height = {"Medium (600px)": 600, "Large (800px)": 800, "Extra Large (1000px)": 1000, "Full Width": None}[preview_size]
    
    if comparison_mode == "SVG Only":
        display_svg_preview_enhanced(svg_content, height)
    elif comparison_mode == "Side-by-Side" and original_image:
        display_side_by_side_comparison(svg_content, original_image, height)
    elif comparison_mode == "Overlay on Original" and original_image:
        display_overlay_comparison(svg_content, original_image, height)
    elif comparison_mode == "All Engines Comparison":
        if st.session_state.get('run_multi_engine'):
            display_multi_engine_comparison(binary_image, preview_stroke_width)
            st.session_state['run_multi_engine'] = False
        else:
            st.info("👆 Click 'Run All Engines' to compare all available tracing engines on your image.")
    else:
        display_svg_preview_enhanced(svg_content, height)


def display_svg_preview_enhanced(svg_content, height=600):
    """Display SVG preview with enhanced styling and size options."""
    if not svg_content:
        st.warning("⚠️ No SVG content available for preview")
        return
    
    # Method 1: Direct HTML rendering with custom height
    try:
        st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px; border: 1px solid #ddd; text-align: center;">', unsafe_allow_html=True)
        if height:
            st.components.v1.html(svg_content, height=height, scrolling=True)
        else:
            st.components.v1.html(svg_content, scrolling=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"❌ HTML component failed: {str(e)}")
        
        # Fallback to base64 image
        try:
            svg_b64 = base64.b64encode(svg_content.encode('utf-8')).decode()
            img_style = f"max-width: 100%; height: {height}px;" if height else "max-width: 100%; height: auto;"
            img_tag = f'<img src="data:image/svg+xml;base64,{svg_b64}" style="{img_style} background: white; border: 1px solid #ccc;"/>'
            
            st.markdown(
                f'<div style="text-align: center; background-color: white; padding: 20px; border-radius: 5px;">{img_tag}</div>',
                unsafe_allow_html=True
            )
        except Exception as e2:
            st.error(f"❌ Base64 fallback failed: {str(e2)}")


def display_side_by_side_comparison(svg_content, original_image, height=600):
    """Display original image and SVG side by side."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📷 Original Image")
        st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px; border: 1px solid #ddd;">', unsafe_allow_html=True)
        if height:
            st.image(original_image, use_container_width=True)
        else:
            st.image(original_image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 🎨 Vectorized Result")
        display_svg_preview_enhanced(svg_content, height)


def display_overlay_comparison(svg_content, original_image, height=600):
    """Display SVG overlaid on original image."""
    st.markdown("### 🔍 Overlay Comparison")
    st.info("💡 **Overlay View**: SVG paths are composited over the original image for direct comparison")
    
    try:
        # Convert original image to base64
        import io
        img_buffer = io.BytesIO()
        original_image.save(img_buffer, format='PNG')
        img_b64 = base64.b64encode(img_buffer.getvalue()).decode()
        
        # Convert SVG to base64
        svg_b64 = base64.b64encode(svg_content.encode('utf-8')).decode()
        
        # Create overlay HTML
        overlay_style = f"height: {height}px;" if height else "height: auto;"
        overlay_html = f'''
        <div style="position: relative; display: inline-block; background: white; border: 1px solid #ddd; border-radius: 5px; padding: 10px; {overlay_style}">
            <img src="data:image/png;base64,{img_b64}" style="max-width: 100%; height: auto; opacity: 0.7;">
            <img src="data:image/svg+xml;base64,{svg_b64}" style="position: absolute; top: 10px; left: 10px; max-width: calc(100% - 20px); height: auto; opacity: 0.8;">
        </div>
        '''
        
        st.markdown(
            f'<div style="text-align: center;">{overlay_html}</div>',
            unsafe_allow_html=True
        )
        
        # Opacity controls
        st.markdown("🎛️ **Tip**: The original image is shown at 70% opacity with SVG paths overlaid at 80% opacity for better comparison.")
        
    except Exception as e:
        st.error(f"❌ Overlay view failed: {str(e)}")
        st.info("Falling back to side-by-side comparison...")
        display_side_by_side_comparison(svg_content, original_image, height)


def display_multi_engine_comparison(binary_image, stroke_width=0.08):
    """Display results from all available engines in a single view."""
    if binary_image is None:
        st.error("❌ No preprocessed image available for multi-engine comparison")
        return
    
    st.markdown("### 🏁 Multi-Engine Comparison")
    
    # Warning about processing time
    st.warning("⚠️ **Processing Time Warning**: This will run all available engines and may take 2-10+ minutes depending on image complexity.")
    
    if not st.checkbox("I understand this may take several minutes", key="multi_engine_confirm"):
        return
    
    # Get available engines
    available_engines = ["Centerline", "Enhanced Centerline", "Contour", "Hybrid"]
    if POTRACE_AVAILABLE:
        available_engines.append("Potrace")
    
    # Color scheme for different engines
    engine_colors = {
        "Centerline": "#FF6B6B",
        "Enhanced Centerline": "#4ECDC4", 
        "Contour": "#45B7D1",
        "Hybrid": "#96CEB4",
        "Potrace": "#FFEAA7"
    }
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Process each engine
    engine_results = {}
    total_engines = len(available_engines)
    
    for i, engine_name in enumerate(available_engines):
        status_text.text(f"Processing with {engine_name} engine... ({i+1}/{total_engines})")
        progress_bar.progress((i + 0.5) / total_engines)
        
        try:
            # Create engine with default parameters
            engine = create_engine(engine_name, {})
            
            # Trace paths
            start_time = time.time()
            paths = engine.trace(binary_image)
            processing_time = time.time() - start_time
            
            # Generate SVG with engine-specific color
            svg_content = generate_colored_svg(paths, engine_colors.get(engine_name, "#000000"), stroke_width)
            
            engine_results[engine_name] = {
                'paths': paths,
                'svg_content': svg_content,
                'processing_time': processing_time,
                'path_count': len(paths) if paths else 0,
                'color': engine_colors.get(engine_name, "#000000")
            }
            
        except Exception as e:
            st.error(f"❌ {engine_name} engine failed: {str(e)}")
            engine_results[engine_name] = {
                'paths': [],
                'svg_content': '',
                'processing_time': 0,
                'path_count': 0,
                'error': str(e),
                'color': engine_colors.get(engine_name, "#000000")
            }
        
        progress_bar.progress((i + 1) / total_engines)
    
    status_text.text("✅ All engines completed!")
    
    # Display results
    display_multi_engine_results(engine_results)


def generate_colored_svg(paths, color="#000000", stroke_width=0.08):
    """Generate SVG content with specified color and stroke width."""
    if not paths:
        return ""
    
    try:
        exporter = SVGExporter(width=420, height=297)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp:
            tmp_path = tmp.name
        
        # Export with color and configurable stroke width
        exporter.export_paths(paths, tmp_path, stroke_color=color, stroke_width=stroke_width)
        
        if Path(tmp_path).exists():
            svg_content = Path(tmp_path).read_text()
            Path(tmp_path).unlink()
            return svg_content
        
    except Exception as e:
        st.error(f"Error generating colored SVG: {str(e)}")
    
    return ""


def display_multi_engine_results(engine_results):
    """Display comprehensive multi-engine comparison results."""
    if not engine_results:
        st.error("No engine results to display")
        return
    
    # Summary table
    st.subheader("📊 Engine Performance Summary")
    
    summary_data = []
    for engine_name, result in engine_results.items():
        summary_data.append({
            'Engine': engine_name,
            'Paths': result['path_count'],
            'Time (s)': f"{result['processing_time']:.3f}",
            'Status': '✅ Success' if result['path_count'] > 0 else '❌ Failed',
            'Color': result['color']
        })
    
    df = pd.DataFrame(summary_data)
    st.dataframe(df, use_container_width=True)
    
    # Individual previews
    st.subheader("🎨 Individual Engine Results")
    
    cols = st.columns(min(3, len(engine_results)))
    successful_results = {k: v for k, v in engine_results.items() if v['path_count'] > 0}
    
    for i, (engine_name, result) in enumerate(successful_results.items()):
        with cols[i % 3]:
            st.markdown(f"**{engine_name}**")
            st.markdown(f'<div style="border-left: 4px solid {result["color"]}; padding-left: 10px;">', unsafe_allow_html=True)
            
            if result['svg_content']:
                try:
                    svg_b64 = base64.b64encode(result['svg_content'].encode('utf-8')).decode()
                    img_tag = f'<img src="data:image/svg+xml;base64,{svg_b64}" style="max-width: 100%; height: 200px; background: white; border: 1px solid #ccc;"/>'
                    st.markdown(img_tag, unsafe_allow_html=True)
                except:
                    st.text(f"Preview failed for {engine_name}")
            
            st.caption(f"{result['path_count']} paths • {result['processing_time']:.3f}s")
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Combined SVG download
    if len(successful_results) > 1:
        st.subheader("📦 Combined Export")
        
        if st.button("🎨 Generate Combined SVG", type="primary"):
            stroke_width = 0.08  # Default stroke width for combined SVG
            combined_svg = generate_combined_svg(successful_results, stroke_width)
            if combined_svg:
                st.download_button(
                    label="📄 Download Combined SVG (All Engines)",
                    data=combined_svg,
                    file_name="multi_engine_comparison.svg",
                    mime="image/svg+xml"
                )
                
                # Preview combined result
                st.markdown("### 🔍 Combined Preview")
                display_svg_preview_enhanced(combined_svg, 400)


def generate_combined_svg(engine_results, stroke_width=0.08):
    """Generate a single SVG with all engine results in different colors."""
    try:
        # Start SVG
        svg_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" width="420mm" height="297mm" viewBox="0 0 420 297">',
            '<rect width="100%" height="100%" fill="white"/>'
        ]
        
        # Add legend
        legend_y = 10
        svg_lines.append('<g id="legend">')
        for i, (engine_name, result) in enumerate(engine_results.items()):
            if result['path_count'] > 0:
                x = 10 + (i * 80)
                svg_lines.append(f'<rect x="{x}" y="{legend_y}" width="15" height="3" fill="{result["color"]}"/>')
                svg_lines.append(f'<text x="{x + 20}" y="{legend_y + 2}" font-size="4" font-family="Arial">{engine_name}</text>')
        svg_lines.append('</g>')
        
        # Add paths from each engine
        for engine_name, result in engine_results.items():
            if result['paths'] and result['path_count'] > 0:
                svg_lines.append(f'<g id="{engine_name.lower().replace(" ", "_")}" stroke="{result["color"]}" stroke-width="{stroke_width:.3f}mm" fill="none">')
                
                for path in result['paths']:
                    if len(path) >= 2:
                        path_d = f"M{path[0][0]:.2f},{path[0][1]:.2f}"
                        for point in path[1:]:
                            path_d += f" L{point[0]:.2f},{point[1]:.2f}"
                        svg_lines.append(f'<path d="{path_d}"/>')
                
                svg_lines.append('</g>')
        
        svg_lines.append('</svg>')
        
        return '\n'.join(svg_lines)
        
    except Exception as e:
        st.error(f"Error generating combined SVG: {str(e)}")
        return ""


def display_svg_preview(svg_content):
    """Display SVG preview in Streamlit with multiple fallback methods."""
    if not svg_content:
        st.warning("⚠️ No SVG content available for preview")
        return
    
    st.markdown("### 🔍 SVG Preview")
    
    # Method 1: Direct HTML rendering
    try:
        st.info("🎨 Rendering SVG using HTML component...")
        st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px; border: 1px solid #ddd;">', unsafe_allow_html=True)
        st.components.v1.html(svg_content, height=400, scrolling=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.success("✅ SVG rendered successfully")
        
    except Exception as e:
        st.error(f"❌ HTML component failed: {str(e)}")
        
        # Method 2: Base64 embedded image fallback
        try:
            st.info("🔄 Trying base64 image fallback...")
            
            # Convert SVG to base64
            svg_b64 = base64.b64encode(svg_content.encode('utf-8')).decode()
            img_tag = f'<img src="data:image/svg+xml;base64,{svg_b64}" style="max-width: 100%; height: auto; background: white; border: 1px solid #ccc;"/>'
            
            st.markdown(
                f'<div style="text-align: center; background-color: white; padding: 20px; border-radius: 5px;">{img_tag}</div>',
                unsafe_allow_html=True
            )
            st.success("✅ SVG displayed via base64 fallback")
            
        except Exception as e2:
            st.error(f"❌ Base64 fallback failed: {str(e2)}")
            
            # Method 3: Show raw SVG content
            st.warning("⚠️ Showing raw SVG content instead:")
            with st.expander("Raw SVG Content", expanded=True):
                st.code(svg_content[:1000] + "..." if len(svg_content) > 1000 else svg_content, language="xml")
    
    # Always show SVG stats
    with st.expander("📈 SVG Statistics", expanded=False):
        st.text(f"Content length: {len(svg_content)} characters")
        st.text(f"Contains <svg>: {'<svg' in svg_content}")
        st.text(f"Contains <path>: {'<path' in svg_content}")
        path_count = svg_content.count('<path')
        st.text(f"Path elements: {path_count}")
        if path_count == 0:
            st.warning("⚠️ No <path> elements found in SVG - this may be why preview is empty")


def display_metrics(metrics, paths=None, binary_image=None):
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
        
        # Enhanced Quality analysis
        if paths:
            # Original quality analysis
            quality_analyzer = QualityAnalyzer()
            quality_analysis = quality_analyzer.analyze_path_quality(paths)
            
            # Advanced quality analysis
            advanced_analyzer = AdvancedQualityAnalyzer()
            quality_report = advanced_analyzer.analyze_comprehensive(paths, binary_image, "pen_plotting")
            
            with st.expander("📊 Quality Analysis Report", expanded=False):
                # Show quality grade and score prominently
                grade = advanced_analyzer.get_quality_grade(quality_report.overall_score)
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Quality Grade", grade, f"{quality_report.overall_score:.2f}/1.00")
                with col2:
                    st.metric("Smoothness", f"{quality_report.smoothness_score:.2f}")
                with col3:
                    st.metric("Connectivity", f"{quality_report.connectivity_score:.2f}")
                
                # Show recommendations
                st.markdown("**💡 Recommendations:**")
                for rec in quality_report.recommendations:
                    st.markdown(f"- {rec}")
                
                # Detailed metrics in expandable section
                with st.expander("Detailed Metrics"):
                    formatted_report = advanced_analyzer.format_report(quality_report)
                    st.text(formatted_report)
                    
                    # Show usage of quality_analysis
                    st.caption(f"Quality analysis complete: {len(quality_analysis)} metrics analyzed")


def export_section(svg_content, paths, metrics):
    """Enhanced export options section with better validation."""
    st.markdown("### 📦 Export Options")
    
    # Validate inputs and show status
    has_svg = bool(svg_content and svg_content.strip())
    has_paths = bool(paths)
    
    col_status1, col_status2, col_status3 = st.columns(3)
    with col_status1:
        st.metric("SVG Content", "✅ Ready" if has_svg else "❌ Missing", 
                 f"{len(svg_content)} chars" if has_svg else "0 chars")
    with col_status2:
        st.metric("Paths", "✅ Ready" if has_paths else "❌ Missing",
                 f"{len(paths)} paths" if has_paths else "0 paths")
    with col_status3:
        st.metric("Metrics", "✅ Ready" if metrics else "❌ Missing",
                 f"{metrics.get('processing_time', 0):.2f}s" if metrics else "N/A")
    
    if has_svg or has_paths:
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
                st.info("📐 Default: A3 Landscape (420×297mm). Also try: A4 Portrait (210×297mm), A4 Landscape (297×210mm)")
                canvas_width = st.number_input("Width (mm)", value=420, min_value=50, max_value=500)
                canvas_height = st.number_input("Height (mm)", value=297, min_value=50, max_value=500)
                stroke_width = st.number_input("Stroke Width (mm)", value=0.1, min_value=0.1, max_value=5.0, step=0.1)
                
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
    
    else:
        st.warning("⚠️ No valid content available for export")
        st.info("To generate exportable content:")
        st.markdown("""1. Upload an image
2. Adjust preprocessing parameters (threshold, inversion)
3. Click 'Update Preview' to trace paths
4. Try different engines if current one fails""")
        
        # Debug export options
        if svg_content or paths or metrics:
            with st.expander("🔍 Debug Export Options"):
                if svg_content:
                    st.download_button(
                        "Download Raw SVG (Debug)",
                        data=svg_content,
                        file_name="debug_raw.svg",
                        mime="image/svg+xml"
                    )
                if metrics:
                    st.download_button(
                        "Download Metrics (Debug)",
                        data=str(metrics),
                        file_name="debug_metrics.txt",
                        mime="text/plain"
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
        
        st.markdown('<div style="background-color: white; padding: 10px; border-radius: 5px; text-align: center;">', unsafe_allow_html=True)
        st.image(image, caption="Test Image", width=400)
        st.markdown('</div>', unsafe_allow_html=True)
        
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
            for fig in comparison_figures:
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
    st.caption(f"Export format: {export_format.replace('_', ' ').title()}")
    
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
        
        for fig in batch_figures:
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


def pipeline_editor_page():
    """Advanced pipeline editor with visual preprocessing and parameter management."""
    st.header("🔧 Pipeline Editor")
    st.markdown("*Advanced preprocessing pipeline with visual step-by-step control*")
    
    # Initialize components
    if 'parameter_manager' not in st.session_state:
        st.session_state.parameter_manager = ParameterManager()
    if 'visual_processor' not in st.session_state:
        st.session_state.visual_processor = VisualPipelineProcessor()
    
    pm = st.session_state.parameter_manager
    vp = st.session_state.visual_processor
    
    # Upload image
    uploaded_file = st.file_uploader(
        "Upload an image for pipeline editing",
        type=['png', 'jpg', 'jpeg'],
        help="Upload your artwork to test the preprocessing pipeline"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("🖼️ Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            info = {
                'size': f"{image.size[0]} × {image.size[1]} pixels",
                'mode': image.mode,
                'format': image.format
            }
            
            with st.expander("📊 Image Information"):
                for key, value in info.items():
                    st.text(f"{key}: {value}")
        
        with col2:
            st.subheader("⚙️ Pipeline Configuration")
            
            # Preset selection
            presets = pm.get_presets_by_category("Line Art") | pm.get_presets_by_category("Sketches")
            preset_names = ["Custom"] + list(presets.keys())
            
            selected_preset = st.selectbox(
                "Choose a preset:",
                preset_names,
                help="Select a predefined pipeline configuration"
            )
            
            if selected_preset != "Custom":
                preset = pm.get_preset(selected_preset)
                if preset:
                    st.info(f"**{preset.description}**")
                    st.text(f"Use case: {preset.use_case}")
                    st.text(f"Difficulty: {preset.difficulty}")
                    
                    # Load preset into visual processor
                    try:
                        pipeline = pm.create_processing_pipeline(selected_preset)
                        st.success(f"✅ Loaded {len(pipeline)} pipeline steps")
                    except Exception as e:
                        st.error(f"Failed to load preset: {e}")
                        pipeline = []
                else:
                    pipeline = []
            else:
                # Custom pipeline builder
                st.markdown("### 🛠️ Custom Pipeline Builder")
                pipeline = build_custom_pipeline(pm)
            
            # Process pipeline if we have one
            if pipeline and st.button("🔄 Process Pipeline", type="primary"):
                with st.spinner("Processing pipeline..."):
                    try:
                        visualizations = vp.process_pipeline_visual(image_array, pipeline)
                        st.session_state.pipeline_visualizations = visualizations
                        st.session_state.pipeline_processed = True
                        st.success(f"✅ Pipeline processed: {len(visualizations)} steps")
                    except Exception as e:
                        st.error(f"Pipeline processing failed: {e}")
        
        # Display pipeline results
        if st.session_state.get('pipeline_processed') and st.session_state.get('pipeline_visualizations'):
            display_pipeline_results(st.session_state.pipeline_visualizations, vp)
    
    else:
        # Display available presets and parameter information
        st.markdown("### 🎯 Available Presets")
        
        categories = pm.get_preset_categories()
        for category in categories:
            with st.expander(f"📁 {category}"):
                category_presets = pm.get_presets_by_category(category)
                for name, preset in category_presets.items():
                    st.markdown(f"**{name}**")
                    st.text(f"Description: {preset.description}")
                    st.text(f"Difficulty: {preset.difficulty}")
                    st.text(f"Use case: {preset.use_case}")
                    st.markdown("---")
        
        # Show parameter categories
        st.markdown("### 📋 Parameter Categories")
        param_categories = pm.get_categories()
        selected_category = st.selectbox("Explore parameters:", param_categories)
        
        if selected_category:
            category_params = pm.get_parameters_by_category(selected_category)
            st.markdown(f"#### Parameters in {selected_category}")
            
            for name, param in category_params.items():
                with st.expander(f"📄 {name}"):
                    st.text(f"Type: {param.parameter_type.value}")
                    st.text(f"Default: {param.default}")
                    st.text(f"Description: {param.description}")
                    if param.tooltip:
                        st.text(f"Tooltip: {param.tooltip}")
                    if param.advanced:
                        st.text("⚠️ Advanced parameter")


def build_custom_pipeline(pm):
    """Build a custom preprocessing pipeline."""
    st.markdown("#### Add Processing Steps")
    
    if 'custom_pipeline' not in st.session_state:
        st.session_state.custom_pipeline = []
    
    # Add step interface
    with st.expander("➕ Add New Step"):
        categories = pm.get_categories()
        step_category = st.selectbox("Step category:", categories)
        
        if step_category:
            # Get category parameters for potential future use
            category_params = pm.get_parameters_by_category(step_category)
            
            # Map categories to operations
            category_to_operation = {
                "Noise Reduction": "filter",
                "Binarization": "threshold", 
                "Shape Processing": "morphology",
                "Enhancement": "contrast_enhance",
                "Image Preparation": "resize"
            }
            
            operation = category_to_operation.get(step_category, "filter")
            
            # Build step parameters
            step_params = {}
            
            if operation == "filter":
                filter_type = st.selectbox("Filter type:", ["gaussian", "bilateral", "median", "non_local_means"])
                step_params["type"] = filter_type
                
                if filter_type == "gaussian":
                    step_params["sigma"] = st.slider("Sigma:", 0.1, 5.0, 1.0, 0.1)
                elif filter_type == "bilateral":
                    step_params["d"] = st.slider("Diameter:", 3, 15, 9, 2)
                    step_params["sigma_color"] = st.slider("Sigma Color:", 10.0, 150.0, 75.0, 5.0)
                    step_params["sigma_space"] = st.slider("Sigma Space:", 10.0, 150.0, 75.0, 5.0)
            
            elif operation == "threshold":
                method = st.selectbox("Method:", ["adaptive_gaussian", "adaptive_mean", "otsu"])
                step_params["method"] = method
                
                if "adaptive" in method:
                    step_params["block_size"] = st.slider("Block size:", 3, 31, 11, 2)
                    step_params["c"] = st.slider("C value:", -10.0, 10.0, 2.0, 0.5)
            
            elif operation == "morphology":
                morph_op = st.selectbox("Operation:", ["opening", "closing", "gradient", "tophat", "erosion", "dilation"])
                step_params["operation"] = morph_op
                step_params["kernel_size"] = st.slider("Kernel size:", 1, 15, 3)
                step_params["kernel_shape"] = st.selectbox("Kernel shape:", ["ellipse", "rectangle", "cross"])
            
            step_name = st.text_input("Step name:", f"{operation}_{len(st.session_state.custom_pipeline)}")
            step_description = st.text_input("Description:", f"{operation.title()} step")
            
            if st.button("➕ Add Step"):
                from preprocessing.image_prep import ProcessingStep
                step = ProcessingStep(
                    name=step_name,
                    operation=operation,
                    parameters=step_params,
                    description=step_description
                )
                st.session_state.custom_pipeline.append(step)
                st.success(f"Added step: {step_name}")
    
    # Display current pipeline
    st.markdown("#### Current Pipeline")
    if st.session_state.custom_pipeline:
        for i, step in enumerate(st.session_state.custom_pipeline):
            col1, col2, col3 = st.columns([3, 1, 1])
            
            with col1:
                st.text(f"{i+1}. {step.name} ({step.operation})")
                st.caption(step.description)
            
            with col2:
                step.enabled = st.checkbox("Enabled", value=step.enabled, key=f"enable_{i}")
            
            with col3:
                if st.button("🗑️", key=f"delete_{i}"):
                    st.session_state.custom_pipeline.pop(i)
                    st.experimental_rerun()
        
        # Clear pipeline
        if st.button("🗑️ Clear Pipeline"):
            st.session_state.custom_pipeline = []
            st.experimental_rerun()
    else:
        st.info("No steps in pipeline. Add steps above.")
    
    return st.session_state.custom_pipeline


def display_pipeline_results(visualizations, vp):
    """Display comprehensive pipeline processing results."""
    st.markdown("---")
    st.header("🔍 Pipeline Results")
    
    # Pipeline summary
    summary = vp.get_pipeline_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Steps", summary.get('total_steps', 0))
    with col2:
        st.metric("Processing Time", f"{summary.get('total_time', 0):.3f}s")
    with col3:
        st.metric("Quality Steps", len([v for v in visualizations if v.quality_metrics]))
    with col4:
        if summary.get('quality_progression'):
            final_contrast = summary['quality_progression'][-1].get('contrast', 0)
            st.metric("Final Contrast", f"{final_contrast:.3f}")
    
    # Step-by-step visualization
    st.subheader("📸 Step-by-Step Processing")
    
    # Navigation
    step_names = [f"{i+1}. {viz.step_name}" for i, viz in enumerate(visualizations)]
    selected_step_idx = st.selectbox("Jump to step:", range(len(step_names)), format_func=lambda x: step_names[x])
    
    if 0 <= selected_step_idx < len(visualizations):
        viz = visualizations[selected_step_idx]
        
        # Display step details
        st.markdown(f"### Step {selected_step_idx + 1}: {viz.step_name}")
        st.text(f"Description: {viz.description}")
        st.text(f"Processing time: {viz.processing_time:.4f}s")
        
        # Before/After comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Input")
            st.image(viz.input_image, caption="Before", use_column_width=True)
        
        with col2:
            st.markdown("#### Output") 
            st.image(viz.output_image, caption="After", use_column_width=True)
        
        # Quality metrics
        if viz.quality_metrics:
            st.markdown("#### Quality Metrics")
            metrics_cols = st.columns(len(viz.quality_metrics))
            
            for i, (metric, value) in enumerate(viz.quality_metrics.items()):
                with metrics_cols[i]:
                    st.metric(metric.replace('_', ' ').title(), f"{value:.3f}")
        
        # Parameters used
        if viz.parameters:
            with st.expander("⚙️ Parameters Used"):
                st.json(viz.parameters)
    
    # Quality progression chart
    if summary.get('quality_progression'):
        st.subheader("📈 Quality Progression")
        
        # Create progression chart
        import plotly.graph_objects as go
        
        steps = [q['step'] for q in summary['quality_progression']]
        contrast_values = [q.get('contrast', 0) for q in summary['quality_progression']]
        edge_density = [q.get('edge_density', 0) for q in summary['quality_progression']]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=steps,
            y=contrast_values,
            mode='lines+markers',
            name='Contrast',
            line=dict(color='blue')
        ))
        
        fig.add_trace(go.Scatter(
            x=steps,
            y=edge_density,
            mode='lines+markers',
            name='Edge Density',
            line=dict(color='red'),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title="Quality Metrics Progression Through Pipeline",
            xaxis_title="Processing Steps",
            yaxis_title="Contrast",
            yaxis2=dict(
                title="Edge Density",
                overlaying='y',
                side='right'
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Processing tree visualization
    tree = vp.get_processing_tree()
    if tree.get('children'):
        st.subheader("🌳 Processing Tree")
        
        with st.expander("Pipeline Structure"):
            st.json(tree)
    
    # Export pipeline configuration
    st.subheader("💾 Export Pipeline")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📋 Export Configuration"):
            config = vp.export_pipeline_config()
            st.download_button(
                "📄 Download Pipeline JSON",
                data=config,
                file_name="pipeline_config.json",
                mime="application/json"
            )
    
    with col2:
        # Quality analysis
        if st.button("📊 Generate Quality Report"):
            quality = vp.get_quality_analysis()
            if quality:
                report_lines = ["# Pipeline Quality Analysis Report\n"]
                
                if quality.get('step_improvements'):
                    report_lines.append("## Step-by-Step Improvements\n")
                    for improvement in quality['step_improvements']:
                        report_lines.append(f"### {improvement['step']}")
                        for metric, data in improvement['improvements'].items():
                            change = data.get('change', 0)
                            symbol = "↑" if change > 0 else "↓" if change < 0 else "→"
                            report_lines.append(f"- {metric}: {data['before']:.3f} → {data['after']:.3f} {symbol}")
                        report_lines.append("")
                
                if quality.get('overall_change'):
                    report_lines.append("## Overall Changes\n")
                    for metric, data in quality['overall_change'].items():
                        change_pct = data.get('change_percent', 0)
                        report_lines.append(f"- {metric}: {change_pct:+.1f}% change")
                
                report = "\n".join(report_lines)
                
                st.download_button(
                    "📊 Download Quality Report",
                    data=report,
                    file_name="quality_analysis.md",
                    mime="text/markdown"
                )
    
    with col3:
        # Advanced tracing on final result
        if st.button("🎯 Trace Final Result"):
            final_image = visualizations[-1].output_image
            
            # Test with advanced centerline tracer
            tracer = CenterlineTracer(method='zhang_suen')
            skeleton = tracer.trace_centerline(final_image)
            paths = tracer.extract_paths(skeleton, use_skan=False, min_path_length=5)
            
            if paths:
                st.success(f"✅ Traced {len(paths)} paths from processed image")
                
                # Quick SVG generation for preview
                svg_content = generate_svg(paths, stroke_width=0.1)
                if svg_content:
                    st.markdown("#### 🎨 Traced Result Preview")
                    display_svg_preview_enhanced(svg_content, height=300)
                    
                    # Save for later use
                    st.session_state.traced_paths = paths
                    st.session_state.traced_svg = svg_content
            else:
                st.warning("No paths traced from processed image")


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
    
    #### Autotrace
    - Professional **centerline and outline** tracing
    - Advanced **noise removal** and despeckling
    - Highly **configurable** with many parameters
    - Best for technical drawings and professional vectorization
    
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
