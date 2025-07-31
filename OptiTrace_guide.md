# VectorTrace Development Guide

## Project Overview
**Goal:** Create a Python-based multi-engine image vectorization tool optimized for converting hand-drawn digital artwork (especially Procreate exports) into pen plotter-ready vector paths.

**Key Requirements:**
- Modular plugin architecture for different tracing engines
- Stroke weight detection and grouping for multi-pen plotting
- Layer-aware processing
- Optimized SVG output for pen plotters
- Real-time parameter adjustment interface

## Current Development Phase: Core Foundation (Phase 1)

### Immediate Next Steps
1. **Project Structure Setup**
2. **Basic Centerline Engine Implementation** ← START HERE
3. **Stroke Weight Analysis**

---

## Phase 1: Core Foundation (CURRENT PRIORITY)

### Task 1: Project Structure & Architecture
**Status:** Not Started
**Dependencies:** None

**Requirements:**
```
vectortrace/
├── src/
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── base.py           # Abstract TracingEngine class
│   │   └── centerline.py     # First implementation
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── image_prep.py     # Image loading and preprocessing
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── svg_export.py     # SVG generation utilities
│   │   └── path_utils.py     # Path manipulation helpers
│   └── main.py               # CLI interface
├── tests/
├── sample_images/            # Test images from Procreate
├── requirements.txt
└── README.md
```

**Key Components:**
- Abstract `TracingEngine` base class with standard interface
- Image loading pipeline supporting PNG, JPEG, multi-layer formats
- Basic CLI for testing engines
- Unit test framework setup

**Code When Ready:** Ask Claude to implement the base project structure and abstract classes.

---

### Task 2: Basic Centerline Engine Implementation (START HERE)
**Status:** Not Started  
**Dependencies:** Task 1 (project structure)
**Priority:** CRITICAL - This is the MVP

**Algorithm Requirements:**
- Skeletonization: Convert thick lines to single-pixel centerlines
- Vectorization: Convert pixel skeleton to smooth vector paths
- Basic smoothing: Remove jagged edges while preserving character
- SVG output: Generate clean, plotter-ready paths

**Technical Specifications:**
- Input: Preprocessed binary image (black lines on white)
- Output: List of smooth vector paths as SVG
- Libraries: scikit-image (skeletonization), OpenCV (contours), svgwrite
- Configurable parameters: smoothing factor, minimum path length, corner detection

**Success Criteria:**
- Can process a simple hand-drawn line and output smooth SVG
- Preserves overall shape and character of original drawing
- Generates single-stroke paths suitable for pen plotting
- Completes processing in reasonable time (<10s for typical Procreate export)

**Testing Data Needed:**
- Simple line drawings from Procreate (single layer, black on white)
- Varying line weights and styles
- Both curved and angular elements

**Code When Ready:** Ask Claude to implement the centerline tracing engine using Zhang-Suen skeletonization and contour-based vectorization.

---

## Phase 2: Stroke Weight Analysis (NEXT PRIORITY)

### Task 3: Stroke Weight Detection & Grouping
**Status:** Not Started
**Dependencies:** Task 2 (working centerline engine)

**Requirements:**
- Analyze source image to detect line thickness variations
- Configurable thickness binning (e.g., map to 0.3mm, 0.5mm, 0.7mm pens)
- Generate separate path groups for each thickness
- Multi-layer SVG output with proper grouping

**Algorithm Approach:**
- Distance transform to measure line thickness at each point
- Statistical analysis to determine natural thickness clusters
- Path assignment based on average or dominant thickness
- SVG layer generation with meaningful names

**Code When Ready:** Ask Claude to implement thickness detection using distance transforms and clustering.

---

### Task 4: Layer-Aware Processing
**Status:** Not Started
**Dependencies:** Task 3 (stroke weight grouping)

**Requirements:**
- Support multi-layer PNG inputs (transparency-based layers)
- Process each layer independently through tracing pipeline
- Maintain layer relationships and naming in output
- Combine into organized SVG structure

---

## Phase 3: Additional Engines (FUTURE)

### Task 5: Potrace Integration
**Libraries:** pypotrace or subprocess calls to potrace binary
**Purpose:** Handle filled shapes and different artistic styles

### Task 6: Contour-Based Engine  
**Libraries:** OpenCV contour detection
**Purpose:** Alternative approach for comparison and specific use cases

---

## Phase 4: User Interface (FUTURE)

### Task 7: Parameter Interface
**Technology:** Streamlit (recommended for rapid prototyping)
**Features:** Real-time preview, parameter sliders, engine comparison

### Task 8: Batch Processing
**Features:** Multiple image processing, comparison views, quality metrics

---

## Phase 5: Plotting Optimization (FUTURE)

### Task 9: Path Optimization
**Integration:** vpype library for travel time optimization
**Features:** Pen-up minimization, path reordering

### Task 10: Plotter Integration
**Compatibility:** DrawingBotV3, direct HPGL/G-code export

---

## Development Notes & Context

### Target Workflow
Current: Procreate → Export PNG → Photoshop (layer work) → Inkscape (trace) → Plotter
Desired: Procreate → Export PNG → VectorTrace → Plotter

### Pen Plotting Considerations
- Single-stroke paths preferred over filled shapes
- Stroke weight grouping essential for multi-pen setups
- Path order matters for plotting efficiency
- Minimize pen lifts and travel time

### Quality Criteria
- Preserve artistic character of hand-drawn work
- Generate clean, scalable vectors
- Maintain reasonable file sizes
- Process in acceptable time frames
- Compatible with existing plotter workflows

---

## How to Use This Guide

### For Initial Development:
1. Start with Task 2 (Centerline Engine) - this gives immediate usable results
2. Use sample images from your Procreate work for testing
3. Focus on getting one technique working well before adding others

### When Requesting Code:
- Reference specific task numbers and requirements
- Provide sample images when possible
- Specify which libraries/approaches to use
- Ask for modular, testable code that fits the plugin architecture

### For Testing:
- Test with simple drawings first, then increase complexity
- Compare results with current Inkscape workflow
- Measure processing time and output quality
- Validate SVG output with DrawingBotV3

---

## Success Metrics

**Phase 1 Success:** Working centerline tracing that produces plotter-ready SVG from Procreate PNG exports

**Phase 2 Success:** Multi-pen plotting support with intelligent stroke weight grouping

**Overall Success:** Replaces current multi-tool workflow with single, specialized tool optimized for hand-drawn → pen plotted artwork