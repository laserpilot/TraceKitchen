"""Command-line interface for OptiTrace."""

import click
import sys
from pathlib import Path
import json

from preprocessing.image_prep import ImagePreprocessor
from engines.centerline import CenterlineEngine
from utils.svg_export import SVGExporter


@click.command()
@click.argument('input_path', type=click.Path(exists=True, path_type=Path))
@click.option('--output', '-o', type=click.Path(path_type=Path), 
              help='Output SVG file path (default: input_name.svg)')
@click.option('--engine', '-e', default='centerline', 
              type=click.Choice(['centerline']),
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
@click.option('--stroke-width', default=0.5, type=float,
              help='SVG stroke width in mm')
@click.option('--canvas-width', default=210, type=float,
              help='Canvas width in mm')
@click.option('--canvas-height', default=297, type=float,
              help='Canvas height in mm')
@click.option('--verbose', '-v', is_flag=True,
              help='Show detailed processing information')
@click.option('--stats', is_flag=True,
              help='Show path statistics')
def trace(input_path, output, engine, threshold, invert, smoothing, 
          min_length, simplify, stroke_width, canvas_width, canvas_height,
          verbose, stats):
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
        
        # Set up tracing engine
        if engine == 'centerline':
            tracing_engine = CenterlineEngine(
                smoothing_sigma=smoothing,
                min_path_length=min_length,
                douglas_peucker_epsilon=simplify
            )
        else:
            raise ValueError(f"Unknown engine: {engine}")
        
        if verbose:
            click.echo(f"Tracing with {engine} engine...")
        
        # Trace paths
        paths = tracing_engine.trace(binary_image)
        
        if verbose:
            click.echo(f"Found {len(paths)} paths")
        
        # Export to SVG
        if verbose:
            click.echo("Exporting to SVG...")
        
        exporter = SVGExporter(
            width=canvas_width,
            height=canvas_height
        )
        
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
    
    # Centerline engine
    centerline = CenterlineEngine()
    config = centerline.get_default_config()
    info = centerline.get_engine_info()
    
    click.echo(f"• {info['name']}")
    click.echo(f"  Description: Converts thick lines to centerline vectors using skeletonization")
    click.echo(f"  Version: {info['version']}")
    click.echo("  Default Configuration:")
    for key, value in config.items():
        click.echo(f"    {key}: {value}")
    click.echo()


cli.add_command(trace)

if __name__ == '__main__':
    cli()