"""Command-line interface for OptiTrace."""

import click
import sys
from pathlib import Path
import json

from preprocessing.image_prep import ImagePreprocessor
from engines.centerline import CenterlineEngine
from engines.simple_centerline import SimpleCenterlineEngine
from engines.weighted_centerline import WeightedCenterlineEngine
from engines.contour import ContourEngine
from engines.hybrid import HybridEngine
from utils.svg_export import SVGExporter
from utils.engine_comparison import EngineComparator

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


@click.command()
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.option('--output', '-o', type=click.Path(path_type=Path), 
              help='Output SVG file path (default: input_name.svg)')
@click.option('--engine', '-e', default='hybrid', 
              type=click.Choice(['centerline', 'simple_centerline', 'weighted', 'contour', 'potrace', 'autotrace', 'hybrid']),
              help='Tracing engine to use')
@click.option('--threshold', '-t', default=127, type=int,
              help='Binary threshold (0-255)')
@click.option('--invert', is_flag=True,
              help='Invert binary image (white lines on black background)')
@click.option('--smoothing', default=0.8, type=float,
              help='Gaussian smoothing sigma')
@click.option('--min-length', default=10, type=int,
              help='Minimum path length in pixels')
@click.option('--simplify', default=1.0, type=float,
              help='Path simplification tolerance (Douglas-Peucker)')
@click.option('--stroke-width', default=0.1, type=float,
              help='SVG stroke width in mm')
@click.option('--canvas-width', default=210, type=float,
              help='Canvas width in mm')
@click.option('--canvas-height', default=297, type=float,
              help='Canvas height in mm')
@click.option('--verbose', '-v', is_flag=True,
              help='Show detailed processing information')
@click.option('--stats', is_flag=True,
              help='Show path statistics')
@click.option('--multi-pen', is_flag=True,
              help='Enable multi-pen analysis (group paths by stroke weight)')
@click.option('--clustering', default='kmeans',
              type=click.Choice(['kmeans', 'threshold']),
              help='Clustering method for stroke weight grouping')
@click.option('--pen-sizes', type=str,
              help='Comma-separated list of target pen sizes in mm (e.g., "0.3,0.5,0.7")')
@click.option('--suggest-pens', is_flag=True,
              help='Analyze image and suggest optimal pen configuration')
def trace(input_path, output, engine, threshold, invert, smoothing, 
          min_length, simplify, stroke_width, canvas_width, canvas_height,
          verbose, stats, multi_pen, clustering, pen_sizes, suggest_pens):
    """Trace an image and convert it to SVG paths for pen plotting.
    
    INPUT_PATH: Path to the input image file (PNG, JPEG, etc.)
    """
    
    try:
        # Set up output path
        if not output:
            output = input_path.with_suffix('.svg')
        
        if verbose:
            click.echo(f"Processing: {input_path}")
            click.echo(f"Output: {output}")
            click.echo(f"Engine: {engine}")
        
        # Load and preprocess image
        preprocessor = ImagePreprocessor()
        
        if verbose:
            click.echo("Loading image...")
        
        image = preprocessor.load_image(str(input_path))
        
        if verbose:
            info = preprocessor.get_image_info(image)
            click.echo(f"Image info: {info['shape']} {info['color_space']}")
        
        # Prepare image for tracing
        if verbose:
            click.echo("Preprocessing image...")
        
        binary_image = preprocessor.prepare_for_tracing(
            image, 
            invert=invert
        )
        
        # Parse pen sizes if provided
        parsed_pen_sizes = None
        if pen_sizes:
            try:
                parsed_pen_sizes = [float(x.strip()) for x in pen_sizes.split(',')]
                if verbose:
                    click.echo(f"Using pen sizes: {parsed_pen_sizes} mm")
            except ValueError:
                click.echo(f"Error: Invalid pen sizes format: {pen_sizes}", err=True)
                sys.exit(1)
        
        # Set up tracing engine
        use_weighted = multi_pen or suggest_pens or engine == 'weighted'
        
        if use_weighted:
            tracing_engine = WeightedCenterlineEngine(
                smoothing_sigma=smoothing,
                min_path_length=min_length,
                douglas_peucker_epsilon=simplify,
                enable_stroke_analysis=True,
                clustering_method=clustering,
                pen_sizes=parsed_pen_sizes
            )
        elif engine == 'centerline':
            tracing_engine = CenterlineEngine(
                smoothing_sigma=smoothing,
                min_path_length=min_length,
                douglas_peucker_epsilon=simplify
            )
        elif engine == 'simple_centerline':
            tracing_engine = SimpleCenterlineEngine(
                smoothing_sigma=smoothing,
                min_path_length=min_length,
                douglas_peucker_epsilon=simplify
            )
        elif engine == 'contour':
            tracing_engine = ContourEngine(
                smoothing_sigma=smoothing,
                douglas_peucker_epsilon=simplify
            )
        elif engine == 'potrace':
            if not POTRACE_AVAILABLE:
                click.echo("Error: Potrace engine not available. Install pypotrace or system potrace binary.", err=True)
                sys.exit(1)
            tracing_engine = PotraceEngine()
        elif engine == 'autotrace':
            if not AUTOTRACE_AVAILABLE:
                click.echo("Error: Autotrace engine not available. Install autotrace binary.", err=True)
                sys.exit(1)
            tracing_engine = AutotraceEngine()
        elif engine == 'hybrid':
            tracing_engine = HybridEngine(
                centerline_config={
                    'smoothing_sigma': smoothing,
                    'min_path_length': min_length,
                    'douglas_peucker_epsilon': simplify
                },
                contour_config={
                    'smoothing_sigma': smoothing,
                    'douglas_peucker_epsilon': simplify
                }
            )
        else:
            raise ValueError(f"Unknown engine: {engine}")
        
        if verbose:
            engine_name = "weighted centerline" if use_weighted else engine
            click.echo(f"Tracing with {engine_name} engine...")
        
        # Handle pen configuration suggestion
        if suggest_pens:
            if verbose:
                click.echo("Analyzing image for pen configuration suggestions...")
            
            pen_config = tracing_engine.suggest_pen_configuration(binary_image)
            click.echo("\n🖊️  Pen Configuration Suggestions:")
            click.echo(f"  Suggested pen sizes: {pen_config['suggested_pen_sizes']} mm")
            click.echo(f"  Thickness range: {pen_config['thickness_range']['min']:.1f} - {pen_config['thickness_range']['max']:.1f} pixels")
            click.echo(f"  Number of thickness groups: {pen_config['num_thickness_groups']}")
            
            if pen_config['group_info']:
                click.echo("  Group details:")
                for group_name, info in pen_config['group_info'].items():
                    click.echo(f"    {group_name}: {info['num_paths']} paths, {info['total_points']} points")
            
            click.echo()
        
        # Trace paths
        if use_weighted:
            results = tracing_engine.trace_with_weights(binary_image)
            paths = results["paths"]
            grouped_paths = results["grouped_paths"]
            stroke_analysis = results["stroke_analysis"]
        else:
            paths = tracing_engine.trace(binary_image)
            grouped_paths = {"default": paths}
            stroke_analysis = None
        
        if verbose:
            click.echo(f"Found {len(paths)} paths")
        
        # Export to SVG
        if verbose:
            if len(grouped_paths) > 1:
                click.echo(f"Exporting to SVG with {len(grouped_paths)} pen groups...")
            else:
                click.echo("Exporting to SVG...")
        
        exporter = SVGExporter(
            width=canvas_width,
            height=canvas_height
        )
        
        # Export grouped paths if we have multiple groups, otherwise single export
        if len(grouped_paths) > 1:
            exporter.export_grouped_paths(
                grouped_paths,
                str(output),
                stroke_analysis=stroke_analysis
            )
        else:
            exporter.export_paths(
                paths,
                str(output),
                stroke_width=stroke_width
            )
        
        # Show statistics if requested
        if stats:
            path_stats = exporter.get_path_stats(paths)
            click.echo("\nPath Statistics:")
            click.echo(f"  Total paths: {path_stats['total_paths']}")
            click.echo(f"  Total points: {path_stats['total_points']}")
            click.echo(f"  Total length: {path_stats['total_length']:.1f} pixels")
            click.echo(f"  Average path length: {path_stats['avg_path_length']:.1f} pixels")
            bbox = path_stats['bbox']
            click.echo(f"  Bounding box: ({bbox[0]:.1f}, {bbox[1]:.1f}) to ({bbox[2]:.1f}, {bbox[3]:.1f})")
            
            # Show stroke weight statistics if available
            if stroke_analysis and len(grouped_paths) > 1:
                click.echo("\nStroke Weight Analysis:")
                thickness_stats = stroke_analysis["statistics"]["thickness_stats"]
                click.echo(f"  Thickness range: {thickness_stats['min']:.1f} - {thickness_stats['max']:.1f} pixels")
                click.echo(f"  Average thickness: {thickness_stats['mean']:.1f} ± {thickness_stats['std']:.1f} pixels")
                
                click.echo(f"  Pen groups ({len(grouped_paths)}):")
                for group_name, group_paths in grouped_paths.items():
                    group_stats = exporter.get_path_stats(group_paths)
                    click.echo(f"    {group_name}: {len(group_paths)} paths, {group_stats['total_length']:.1f}px total")
        
        click.echo(f"✓ Successfully traced to {output}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@click.group()
def cli():
    """OptiTrace: Multi-engine image vectorization for pen plotting."""
    pass


@cli.command()
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
def info(input_path):
    """Show information about an image file."""
    try:
        preprocessor = ImagePreprocessor()
        image = preprocessor.load_image(str(input_path))
        info = preprocessor.get_image_info(image)
        
        click.echo(f"File: {input_path}")
        click.echo(f"Dimensions: {info['shape'][1]} × {info['shape'][0]} pixels")
        click.echo(f"Color Space: {info['color_space']}")
        click.echo(f"Data Type: {info['dtype']}")
        click.echo(f"Value Range: {info['min_value']} - {info['max_value']}")
        click.echo(f"Mean Value: {info['mean_value']:.1f}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
def engines():
    """List available tracing engines and their configurations."""
    click.echo("Available Tracing Engines:\n")
    
    # Define engines to show
    engine_classes = [
        CenterlineEngine,
        SimpleCenterlineEngine,
        WeightedCenterlineEngine,
        ContourEngine,
        HybridEngine
    ]
    
    # Add Potrace if available
    if POTRACE_AVAILABLE:
        engine_classes.append(PotraceEngine)
    
    # Add Autotrace if available
    if AUTOTRACE_AVAILABLE:
        engine_classes.append(AutotraceEngine)
    
    for engine_class in engine_classes:
        try:
            engine = engine_class()
            config = engine.get_default_config()
            info = engine.get_engine_info()
            
            click.echo(f"• {info['name']}")
            click.echo(f"  Description: {info['description']}")
            click.echo(f"  Version: {info['version']}")
            
            # Show a subset of config for readability
            important_keys = ['smoothing_sigma', 'min_path_length', 'douglas_peucker_epsilon', 
                            'enable_stroke_analysis', 'selection_mode', 'contour_mode']
            relevant_config = {k: v for k, v in config.items() if k in important_keys}
            
            if relevant_config:
                click.echo("  Key Configuration:")
                for key, value in relevant_config.items():
                    click.echo(f"    {key}: {value}")
            click.echo()
            
        except Exception as e:
            click.echo(f"• {engine_class.__name__} (Error: {e})")
            click.echo()
    
    notes = []
    if not POTRACE_AVAILABLE:
        notes.append("Potrace engine not available. Install pypotrace for additional tracing options.")
    if not AUTOTRACE_AVAILABLE:
        notes.append("Autotrace engine not available. Install autotrace binary for professional vectorization.")
    
    if notes:
        click.echo("Notes:")
        for note in notes:
            click.echo(f"  - {note}")


@cli.command()
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.option('--verbose', '-v', is_flag=True, help='Show detailed comparison results')
def compare(input_path, verbose):
    """Compare all available tracing engines on an image."""
    try:
        click.echo(f"Comparing engines on: {input_path}")
        
        # Load and preprocess image
        preprocessor = ImagePreprocessor()
        image = preprocessor.load_image(str(input_path))
        binary_image = preprocessor.prepare_for_tracing(image, invert=True)
        
        # Create hybrid engine for comparison
        hybrid_engine = HybridEngine()
        
        # Perform comparison
        comparison_results = hybrid_engine.compare_all_engines(binary_image)
        
        if verbose:
            click.echo("\n" + comparison_results["report"])
        else:
            # Show summary
            metrics = comparison_results["engine_metrics"]
            if metrics:
                click.echo("\nEngine Performance Summary:")
                sorted_engines = sorted(metrics.items(), 
                                      key=lambda x: (x[1].smoothness_score + 1/(1+x[1].efficiency_score))/2, 
                                      reverse=True)
                
                for i, (name, m) in enumerate(sorted_engines):
                    rank = "🏆" if i == 0 else f"{i+1}."
                    click.echo(f"  {rank} {name}: {m.num_paths} paths, {m.processing_time:.3f}s, efficiency {m.efficiency_score:.2f}")
                
                click.echo(f"\nRecommended: {sorted_engines[0][0]}")
            
            analysis = comparison_results["image_analysis"]
            click.echo(f"Image type: {analysis['image_type']}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
def suggest(input_path):
    """Suggest the best tracing engine for an image."""
    try:
        click.echo(f"Analyzing: {input_path}")
        
        # Load and preprocess image
        preprocessor = ImagePreprocessor()
        image = preprocessor.load_image(str(input_path))
        binary_image = preprocessor.prepare_for_tracing(image, invert=True)
        
        # Get suggestion
        hybrid_engine = HybridEngine()
        suggestion = hybrid_engine.suggest_best_engine(binary_image)
        
        click.echo(f"\n🎯 Recommended Engine: {suggestion['recommended_engine']}")
        click.echo(f"📊 Image Type: {suggestion['image_type']}")
        click.echo(f"💡 Reasoning: {suggestion['reasoning']}")
        
        if suggestion['alternatives']:
            click.echo(f"🔄 Alternatives: {', '.join(suggestion['alternatives'])}")
        
        stats = suggestion['image_stats']
        click.echo(f"\n📈 Image Statistics:")
        click.echo(f"  Components: {stats['components']}")
        click.echo(f"  Foreground ratio: {stats['foreground_ratio']:.1%}")
        
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
def web():
    """Launch the interactive web interface."""
    import subprocess
    import sys
    from pathlib import Path
    
    # Get path to web app
    webapp_path = Path(__file__).parent / "web_app.py"
    
    if not webapp_path.exists():
        click.echo("Error: Web app not found", err=True)
        sys.exit(1)
    
    click.echo("🎨 Starting OptiTrace Web Interface...")
    click.echo("📱 Opening in your default browser...")
    click.echo("🔧 Use Ctrl+C to stop the server")
    click.echo("-" * 50)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(webapp_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        click.echo("\n👋 OptiTrace web interface stopped.")
    except Exception as e:
        click.echo(f"Error launching web app: {e}", err=True)
        sys.exit(1)


cli.add_command(trace)
cli.add_command(compare)
cli.add_command(suggest)
cli.add_command(web)

if __name__ == '__main__':
    cli()