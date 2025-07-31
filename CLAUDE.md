# CLAUDE.md

Don't overcomplicate solutions.

Git commit milestones.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OptiTrace is a Python-based multi-engine image vectorization tool designed to convert hand-drawn digital artwork (especially Procreate exports) into pen plotter-ready vector paths. The project aims to replace a complex multi-tool workflow (Procreate → Photoshop → Inkscape → Plotter) with a single specialized tool.

## Development Status

This is currently an empty project in the planning phase. The codebase has not been implemented yet. Refer to `OptiTrace_guide.md` for detailed development phases and requirements.

## Planned Architecture

```
vectortrace/
├── src/
│   ├── engines/
│   │   ├── base.py           # Abstract TracingEngine class
│   │   └── centerline.py     # Primary implementation
│   ├── preprocessing/
│   │   └── image_prep.py     # Image loading and preprocessing
│   ├── utils/
│   │   ├── svg_export.py     # SVG generation utilities
│   │   └── path_utils.py     # Path manipulation helpers
│   └── main.py               # CLI interface
├── tests/
├── sample_images/            # Test images from Procreate
└── requirements.txt
```

## Key Technical Requirements

- **Modular plugin architecture** for different tracing engines
- **Stroke weight detection** and grouping for multi-pen plotting
- **Layer-aware processing** of multi-layer PNG inputs
- **SVG output optimization** for pen plotters (single-stroke paths preferred)
- **Real-time parameter adjustment** interface

## Primary Libraries (Planned)

- `scikit-image` - skeletonization algorithms
- `OpenCV` - contour detection and image processing  
- `svgwrite` - SVG file generation
- `pypotrace` - alternative tracing engine
- `streamlit` - parameter adjustment interface (future)
- `vpype` - path optimization for plotting (future)

## Development Phases

1. **Phase 1 (Current Priority)**: Core foundation with centerline tracing engine
2. **Phase 2**: Stroke weight analysis and grouping
3. **Phase 3**: Additional tracing engines (Potrace, contour-based)
4. **Phase 4**: User interface development
5. **Phase 5**: Plotting optimization and integration

## Development Approach

- Start with **Task 2** (Basic Centerline Engine) from the guide for immediate usable results
- Use **Zhang-Suen skeletonization** and contour-based vectorization
- Focus on **single technique mastery** before adding complexity
- Test with simple line drawings before complex artwork
- Maintain **pen plotter compatibility** throughout development

## Success Criteria

- Process Procreate PNG exports into plotter-ready SVG files
- Preserve artistic character of hand-drawn work
- Generate clean, scalable single-stroke paths
- Complete processing in reasonable time (<10s for typical exports)
- Support multi-pen plotting with intelligent stroke weight grouping

## When Implementing

- Follow the modular plugin architecture outlined in the guide
- Implement abstract `TracingEngine` base class first
- Focus on the centerline engine as the MVP
- Create comprehensive unit tests for each component
- Test with actual Procreate exports when available