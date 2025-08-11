"""Parameter management system with presets, validation, and dynamic configuration."""

from typing import Dict, Any, List, Union, Optional, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
import warnings
from pathlib import Path

from utils.advanced_algorithms import SkeletonizationMethod, AdvancedCurveFitting
from preprocessing.image_prep import ProcessingStep


class ParameterType(Enum):
    """Parameter data types."""
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"
    CHOICE = "choice"
    TUPLE = "tuple"
    LIST = "list"


@dataclass
class ParameterDefinition:
    """Definition of a parameter with validation and UI hints."""
    name: str
    parameter_type: ParameterType
    default: Any
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    step: Optional[Union[int, float]] = None
    choices: Optional[List[Any]] = None
    description: str = ""
    tooltip: str = ""
    category: str = "General"
    advanced: bool = False
    validator: Optional[Callable[[Any], bool]] = None
    dependency: Optional[str] = None  # Parameter this depends on
    dependency_value: Optional[Any] = None  # Value that enables this parameter


@dataclass
class ParameterPreset:
    """A preset configuration with parameters and metadata."""
    name: str
    description: str
    category: str
    parameters: Dict[str, Any]
    use_case: str = ""
    difficulty: str = "intermediate"  # beginner, intermediate, advanced
    tags: List[str] = field(default_factory=list)


class ParameterManager:
    """Comprehensive parameter management system."""
    
    def __init__(self):
        """Initialize parameter manager with all system parameters."""
        self.parameters: Dict[str, ParameterDefinition] = {}
        self.presets: Dict[str, ParameterPreset] = {}
        self._setup_parameters()
        self._setup_presets()
    
    def _setup_parameters(self):
        """Set up all system parameter definitions."""
        
        # =================== IMAGE PREPROCESSING PARAMETERS ===================
        
        # Resize parameters
        self.add_parameter(ParameterDefinition(
            name="max_dimension",
            parameter_type=ParameterType.INT,
            default=2048,
            min_value=512,
            max_value=8192,
            step=256,
            description="Maximum image dimension for processing",
            tooltip="Larger values preserve more detail but increase processing time",
            category="Image Preparation"
        ))
        
        # Filter parameters - Gaussian
        self.add_parameter(ParameterDefinition(
            name="gaussian_sigma",
            parameter_type=ParameterType.FLOAT,
            default=1.0,
            min_value=0.1,
            max_value=5.0,
            step=0.1,
            description="Gaussian blur strength",
            tooltip="Higher values create more smoothing",
            category="Noise Reduction"
        ))
        
        # Filter parameters - Bilateral
        self.add_parameter(ParameterDefinition(
            name="bilateral_d",
            parameter_type=ParameterType.INT,
            default=9,
            min_value=3,
            max_value=15,
            step=2,
            description="Bilateral filter neighborhood diameter",
            tooltip="Larger values smooth more but take longer",
            category="Noise Reduction"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="bilateral_sigma_color",
            parameter_type=ParameterType.FLOAT,
            default=75.0,
            min_value=10.0,
            max_value=150.0,
            step=5.0,
            description="Color difference sensitivity",
            tooltip="Higher values merge more dissimilar colors",
            category="Noise Reduction"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="bilateral_sigma_space",
            parameter_type=ParameterType.FLOAT,
            default=75.0,
            min_value=10.0,
            max_value=150.0,
            step=5.0,
            description="Spatial distance sensitivity",
            tooltip="Higher values consider farther pixels",
            category="Noise Reduction"
        ))
        
        # Filter parameters - Median
        self.add_parameter(ParameterDefinition(
            name="median_kernel_size",
            parameter_type=ParameterType.INT,
            default=5,
            min_value=3,
            max_value=15,
            step=2,
            description="Median filter kernel size (odd numbers only)",
            tooltip="Larger kernels remove bigger noise spots",
            category="Noise Reduction",
            validator=lambda x: x % 2 == 1  # Must be odd
        ))
        
        # Filter parameters - Non-local means
        self.add_parameter(ParameterDefinition(
            name="nlm_h",
            parameter_type=ParameterType.FLOAT,
            default=0.1,
            min_value=0.01,
            max_value=0.3,
            step=0.01,
            description="Non-local means filter strength",
            tooltip="Higher values remove more noise but may blur details",
            category="Noise Reduction",
            advanced=True
        ))
        
        self.add_parameter(ParameterDefinition(
            name="nlm_patch_size",
            parameter_type=ParameterType.INT,
            default=7,
            min_value=3,
            max_value=11,
            step=2,
            description="Patch size for comparison",
            tooltip="Size of patches used for denoising comparison",
            category="Noise Reduction",
            advanced=True
        ))
        
        self.add_parameter(ParameterDefinition(
            name="nlm_patch_distance",
            parameter_type=ParameterType.INT,
            default=11,
            min_value=5,
            max_value=21,
            step=2,
            description="Search window size",
            tooltip="Size of window for searching similar patches",
            category="Noise Reduction",
            advanced=True
        ))
        
        # Threshold parameters
        self.add_parameter(ParameterDefinition(
            name="adaptive_block_size",
            parameter_type=ParameterType.INT,
            default=11,
            min_value=3,
            max_value=31,
            step=2,
            description="Adaptive threshold block size",
            tooltip="Size of neighborhood for adaptive thresholding",
            category="Binarization",
            validator=lambda x: x % 2 == 1  # Must be odd
        ))
        
        self.add_parameter(ParameterDefinition(
            name="adaptive_c",
            parameter_type=ParameterType.FLOAT,
            default=2.0,
            min_value=-10.0,
            max_value=10.0,
            step=0.5,
            description="Adaptive threshold constant",
            tooltip="Constant subtracted from weighted mean",
            category="Binarization"
        ))
        
        # Morphology parameters
        self.add_parameter(ParameterDefinition(
            name="morphology_kernel_size",
            parameter_type=ParameterType.INT,
            default=3,
            min_value=1,
            max_value=15,
            step=1,
            description="Morphological operation kernel size",
            tooltip="Size of structuring element",
            category="Shape Processing"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="morphology_kernel_shape",
            parameter_type=ParameterType.CHOICE,
            default="ellipse",
            choices=["ellipse", "rectangle", "cross"],
            description="Morphological kernel shape",
            tooltip="Shape of structuring element",
            category="Shape Processing"
        ))
        
        # Contrast enhancement
        self.add_parameter(ParameterDefinition(
            name="clahe_clip_limit",
            parameter_type=ParameterType.FLOAT,
            default=2.0,
            min_value=1.0,
            max_value=8.0,
            step=0.1,
            description="CLAHE clipping limit",
            tooltip="Threshold for contrast limiting",
            category="Enhancement"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="clahe_tile_grid_size",
            parameter_type=ParameterType.CHOICE,
            default=(8, 8),
            choices=[(4, 4), (8, 8), (16, 16), (32, 32)],
            description="CLAHE tile grid size",
            tooltip="Size of local regions for enhancement",
            category="Enhancement"
        ))
        
        # Unsharp mask
        self.add_parameter(ParameterDefinition(
            name="unsharp_radius",
            parameter_type=ParameterType.FLOAT,
            default=1.0,
            min_value=0.5,
            max_value=5.0,
            step=0.1,
            description="Unsharp mask radius",
            tooltip="Blur radius for unsharp masking",
            category="Enhancement"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="unsharp_amount",
            parameter_type=ParameterType.FLOAT,
            default=1.0,
            min_value=0.1,
            max_value=2.0,
            step=0.1,
            description="Unsharp mask strength",
            tooltip="Strength of sharpening effect",
            category="Enhancement"
        ))
        
        # =================== SKELETONIZATION PARAMETERS ===================
        
        self.add_parameter(ParameterDefinition(
            name="skeletonization_method",
            parameter_type=ParameterType.CHOICE,
            default="zhang_suen",
            choices=["zhang_suen", "medial_axis", "morphological_thin", "distance_based"],
            description="Skeletonization algorithm",
            tooltip="Method for extracting centerlines from binary images",
            category="Centerline Extraction"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="distance_threshold_ratio",
            parameter_type=ParameterType.FLOAT,
            default=0.7,
            min_value=0.1,
            max_value=1.0,
            step=0.1,
            description="Distance skeleton threshold ratio",
            tooltip="Threshold for distance-based skeleton extraction",
            category="Centerline Extraction",
            dependency="skeletonization_method",
            dependency_value="distance_based"
        ))
        
        # =================== PATH PROCESSING PARAMETERS ===================
        
        self.add_parameter(ParameterDefinition(
            name="min_path_length",
            parameter_type=ParameterType.INT,
            default=10,
            min_value=3,
            max_value=100,
            step=1,
            description="Minimum path length in pixels",
            tooltip="Paths shorter than this are discarded",
            category="Path Processing"
        ))
        
        # RDP Simplification
        self.add_parameter(ParameterDefinition(
            name="rdp_epsilon",
            parameter_type=ParameterType.FLOAT,
            default=1.0,
            min_value=0.1,
            max_value=10.0,
            step=0.1,
            description="RDP simplification tolerance",
            tooltip="Higher values create simpler paths",
            category="Path Processing"
        ))
        
        # Bezier curve fitting
        self.add_parameter(ParameterDefinition(
            name="bezier_max_error",
            parameter_type=ParameterType.FLOAT,
            default=2.0,
            min_value=0.5,
            max_value=5.0,
            step=0.1,
            description="Maximum Bezier fitting error",
            tooltip="Maximum allowed deviation from original path",
            category="Path Processing",
            advanced=True
        ))
        
        # Smoothing
        self.add_parameter(ParameterDefinition(
            name="smoothing_sigma",
            parameter_type=ParameterType.FLOAT,
            default=0.8,
            min_value=0.0,
            max_value=3.0,
            step=0.1,
            description="Path smoothing strength",
            tooltip="Gaussian smoothing applied to paths",
            category="Path Processing"
        ))
        
        # =================== SVG EXPORT PARAMETERS ===================
        
        self.add_parameter(ParameterDefinition(
            name="stroke_width",
            parameter_type=ParameterType.FLOAT,
            default=0.3,
            min_value=0.1,
            max_value=2.0,
            step=0.05,
            description="SVG stroke width in mm",
            tooltip="Pen line width in the output SVG",
            category="SVG Export"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="canvas_width",
            parameter_type=ParameterType.FLOAT,
            default=210.0,
            min_value=50.0,
            max_value=500.0,
            step=5.0,
            description="Canvas width in mm",
            tooltip="Physical width of the plotting area",
            category="SVG Export"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="canvas_height",
            parameter_type=ParameterType.FLOAT,
            default=297.0,
            min_value=50.0,
            max_value=500.0,
            step=5.0,
            description="Canvas height in mm",
            tooltip="Physical height of the plotting area",
            category="SVG Export"
        ))
        
        # =================== STROKE WEIGHT ANALYSIS PARAMETERS ===================
        
        self.add_parameter(ParameterDefinition(
            name="enable_stroke_analysis",
            parameter_type=ParameterType.BOOL,
            default=False,
            description="Enable stroke weight analysis",
            tooltip="Analyze and group paths by stroke thickness",
            category="Multi-Pen"
        ))
        
        self.add_parameter(ParameterDefinition(
            name="clustering_method",
            parameter_type=ParameterType.CHOICE,
            default="kmeans",
            choices=["kmeans", "threshold"],
            description="Stroke clustering method",
            tooltip="Method for grouping similar stroke weights",
            category="Multi-Pen",
            dependency="enable_stroke_analysis",
            dependency_value=True
        ))
        
        self.add_parameter(ParameterDefinition(
            name="num_stroke_clusters",
            parameter_type=ParameterType.INT,
            default=3,
            min_value=2,
            max_value=8,
            step=1,
            description="Number of stroke weight groups",
            tooltip="How many different pen sizes to use",
            category="Multi-Pen",
            dependency="enable_stroke_analysis",
            dependency_value=True
        ))
    
    def add_parameter(self, param: ParameterDefinition):
        """Add a parameter definition."""
        self.parameters[param.name] = param
    
    def get_parameter(self, name: str) -> Optional[ParameterDefinition]:
        """Get parameter definition by name."""
        return self.parameters.get(name)
    
    def get_parameters_by_category(self, category: str) -> Dict[str, ParameterDefinition]:
        """Get all parameters in a specific category."""
        return {name: param for name, param in self.parameters.items() 
                if param.category == category}
    
    def get_categories(self) -> List[str]:
        """Get all parameter categories."""
        return list(set(param.category for param in self.parameters.values()))
    
    def validate_parameter(self, name: str, value: Any) -> Tuple[bool, str]:
        """Validate a parameter value."""
        param = self.get_parameter(name)
        if not param:
            return False, f"Unknown parameter: {name}"
        
        # Type validation
        if param.parameter_type == ParameterType.INT and not isinstance(value, int):
            try:
                value = int(value)
            except (ValueError, TypeError):
                return False, f"Parameter {name} must be an integer"
        
        elif param.parameter_type == ParameterType.FLOAT and not isinstance(value, (int, float)):
            try:
                value = float(value)
            except (ValueError, TypeError):
                return False, f"Parameter {name} must be a number"
        
        elif param.parameter_type == ParameterType.BOOL and not isinstance(value, bool):
            if isinstance(value, str):
                value = value.lower() in ('true', '1', 'yes', 'on')
            else:
                return False, f"Parameter {name} must be a boolean"
        
        elif param.parameter_type == ParameterType.CHOICE:
            if value not in param.choices:
                return False, f"Parameter {name} must be one of: {param.choices}"
        
        # Range validation
        if param.min_value is not None and value < param.min_value:
            return False, f"Parameter {name} must be >= {param.min_value}"
        
        if param.max_value is not None and value > param.max_value:
            return False, f"Parameter {name} must be <= {param.max_value}"
        
        # Custom validator
        if param.validator and not param.validator(value):
            return False, f"Parameter {name} failed custom validation"
        
        return True, ""
    
    def validate_config(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate a complete configuration."""
        errors = []
        
        for name, value in config.items():
            is_valid, error = self.validate_parameter(name, value)
            if not is_valid:
                errors.append(error)
        
        return len(errors) == 0, errors
    
    def _setup_presets(self):
        """Set up parameter presets for different use cases."""
        
        # =================== LINE ART PRESETS ===================
        
        self.add_preset(ParameterPreset(
            name="line_art_clean",
            description="Clean line art with minimal processing",
            category="Line Art",
            use_case="Simple drawings with clean lines",
            difficulty="beginner",
            tags=["line_art", "simple", "clean"],
            parameters={
                "max_dimension": 2048,
                "gaussian_sigma": 0.5,
                "adaptive_block_size": 11,
                "adaptive_c": 2.0,
                "morphology_kernel_size": 2,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "zhang_suen",
                "min_path_length": 10,
                "rdp_epsilon": 1.0,
                "smoothing_sigma": 0.5,
                "stroke_width": 0.3,
                "enable_stroke_analysis": False
            }
        ))
        
        self.add_preset(ParameterPreset(
            name="line_art_detailed",
            description="Preserve fine details in complex line art",
            category="Line Art",
            use_case="Detailed illustrations and technical drawings",
            difficulty="intermediate",
            tags=["line_art", "detailed", "technical"],
            parameters={
                "max_dimension": 4096,
                "bilateral_d": 9,
                "bilateral_sigma_color": 50.0,
                "bilateral_sigma_space": 50.0,
                "adaptive_block_size": 7,
                "adaptive_c": 1.0,
                "morphology_kernel_size": 1,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "medial_axis",
                "min_path_length": 5,
                "rdp_epsilon": 0.5,
                "smoothing_sigma": 0.3,
                "stroke_width": 0.2,
                "enable_stroke_analysis": True,
                "clustering_method": "kmeans",
                "num_stroke_clusters": 3
            }
        ))
        
        # =================== SKETCH PRESETS ===================
        
        self.add_preset(ParameterPreset(
            name="sketch_rough",
            description="Rough sketches with noise reduction",
            category="Sketches",
            use_case="Hand-drawn sketches with artifacts",
            difficulty="beginner",
            tags=["sketch", "rough", "noisy"],
            parameters={
                "max_dimension": 2048,
                "nlm_h": 0.15,
                "nlm_patch_size": 7,
                "nlm_patch_distance": 11,
                "clahe_clip_limit": 3.0,
                "clahe_tile_grid_size": (8, 8),
                "adaptive_block_size": 15,
                "adaptive_c": 3.0,
                "morphology_kernel_size": 3,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "zhang_suen",
                "min_path_length": 15,
                "rdp_epsilon": 2.0,
                "smoothing_sigma": 1.2,
                "stroke_width": 0.4,
                "enable_stroke_analysis": False
            }
        ))
        
        self.add_preset(ParameterPreset(
            name="sketch_artistic",
            description="Preserve artistic character in sketches",
            category="Sketches", 
            use_case="Expressive artwork with varying line weights",
            difficulty="advanced",
            tags=["sketch", "artistic", "expressive"],
            parameters={
                "max_dimension": 3000,
                "bilateral_d": 15,
                "bilateral_sigma_color": 80.0,
                "bilateral_sigma_space": 80.0,
                "unsharp_radius": 1.0,
                "unsharp_amount": 0.8,
                "adaptive_block_size": 11,
                "adaptive_c": 2.0,
                "morphology_kernel_size": 2,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "distance_based",
                "distance_threshold_ratio": 0.6,
                "min_path_length": 8,
                "rdp_epsilon": 1.5,
                "smoothing_sigma": 0.8,
                "stroke_width": 0.5,
                "enable_stroke_analysis": True,
                "clustering_method": "threshold",
                "num_stroke_clusters": 4
            }
        ))
        
        # =================== TECHNICAL DRAWING PRESETS ===================
        
        self.add_preset(ParameterPreset(
            name="technical_precise",
            description="High precision for technical drawings",
            category="Technical",
            use_case="CAD drawings, schematics, blueprints",
            difficulty="advanced",
            tags=["technical", "precise", "cad"],
            parameters={
                "max_dimension": 4096,
                "gaussian_sigma": 0.3,
                "adaptive_block_size": 5,
                "adaptive_c": 1.0,
                "morphology_kernel_size": 1,
                "morphology_kernel_shape": "rectangle",
                "skeletonization_method": "medial_axis",
                "min_path_length": 3,
                "rdp_epsilon": 0.3,
                "smoothing_sigma": 0.1,
                "stroke_width": 0.1,
                "enable_stroke_analysis": True,
                "clustering_method": "threshold",
                "num_stroke_clusters": 2
            }
        ))
        
        # =================== MULTI-PEN PRESETS ===================
        
        self.add_preset(ParameterPreset(
            name="multi_pen_basic",
            description="Basic multi-pen setup with 3 pen sizes",
            category="Multi-Pen",
            use_case="Artwork with distinct line weights",
            difficulty="intermediate",
            tags=["multi_pen", "layered", "variable_width"],
            parameters={
                "max_dimension": 2048,
                "bilateral_d": 9,
                "bilateral_sigma_color": 75.0,
                "bilateral_sigma_space": 75.0,
                "adaptive_block_size": 11,
                "adaptive_c": 2.0,
                "morphology_kernel_size": 3,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "distance_based",
                "distance_threshold_ratio": 0.7,
                "min_path_length": 10,
                "rdp_epsilon": 1.0,
                "smoothing_sigma": 0.8,
                "stroke_width": 0.3,
                "enable_stroke_analysis": True,
                "clustering_method": "kmeans",
                "num_stroke_clusters": 3
            }
        ))
        
        self.add_preset(ParameterPreset(
            name="multi_pen_advanced",
            description="Advanced multi-pen with 5 pen sizes and fine control",
            category="Multi-Pen",
            use_case="Complex artwork with subtle weight variations",
            difficulty="advanced",
            tags=["multi_pen", "advanced", "fine_control"],
            parameters={
                "max_dimension": 3000,
                "nlm_h": 0.1,
                "nlm_patch_size": 7,
                "nlm_patch_distance": 11,
                "clahe_clip_limit": 2.5,
                "clahe_tile_grid_size": (16, 16),
                "adaptive_block_size": 9,
                "adaptive_c": 1.5,
                "morphology_kernel_size": 2,
                "morphology_kernel_shape": "ellipse",
                "skeletonization_method": "distance_based",
                "distance_threshold_ratio": 0.8,
                "min_path_length": 5,
                "rdp_epsilon": 0.8,
                "smoothing_sigma": 0.6,
                "bezier_max_error": 1.5,
                "stroke_width": 0.2,
                "enable_stroke_analysis": True,
                "clustering_method": "kmeans",
                "num_stroke_clusters": 5
            }
        ))
    
    def add_preset(self, preset: ParameterPreset):
        """Add a parameter preset."""
        self.presets[preset.name] = preset
    
    def get_preset(self, name: str) -> Optional[ParameterPreset]:
        """Get preset by name."""
        return self.presets.get(name)
    
    def get_presets_by_category(self, category: str) -> Dict[str, ParameterPreset]:
        """Get all presets in a category."""
        return {name: preset for name, preset in self.presets.items() 
                if preset.category == category}
    
    def get_presets_by_difficulty(self, difficulty: str) -> Dict[str, ParameterPreset]:
        """Get all presets of a certain difficulty."""
        return {name: preset for name, preset in self.presets.items() 
                if preset.difficulty == difficulty}
    
    def get_preset_categories(self) -> List[str]:
        """Get all preset categories."""
        return list(set(preset.category for preset in self.presets.values()))
    
    def search_presets(self, query: str, search_tags: bool = True) -> Dict[str, ParameterPreset]:
        """Search presets by name, description, or tags."""
        query = query.lower()
        results = {}
        
        for name, preset in self.presets.items():
            if query in name.lower() or query in preset.description.lower():
                results[name] = preset
            elif search_tags and any(query in tag.lower() for tag in preset.tags):
                results[name] = preset
        
        return results
    
    def export_preset(self, preset_name: str) -> str:
        """Export preset as JSON string."""
        preset = self.get_preset(preset_name)
        if not preset:
            raise ValueError(f"Preset '{preset_name}' not found")
        
        preset_data = {
            "name": preset.name,
            "description": preset.description,
            "category": preset.category,
            "use_case": preset.use_case,
            "difficulty": preset.difficulty,
            "tags": preset.tags,
            "parameters": preset.parameters
        }
        
        return json.dumps(preset_data, indent=2)
    
    def import_preset(self, json_data: str) -> bool:
        """Import preset from JSON string."""
        try:
            data = json.loads(json_data)
            
            preset = ParameterPreset(
                name=data["name"],
                description=data["description"],
                category=data["category"],
                parameters=data["parameters"],
                use_case=data.get("use_case", ""),
                difficulty=data.get("difficulty", "intermediate"),
                tags=data.get("tags", [])
            )
            
            # Validate preset parameters
            is_valid, errors = self.validate_config(preset.parameters)
            if not is_valid:
                warnings.warn(f"Imported preset has validation errors: {errors}")
            
            self.add_preset(preset)
            return True
            
        except Exception as e:
            warnings.warn(f"Failed to import preset: {e}")
            return False
    
    def get_dependent_parameters(self, param_name: str, current_config: Dict[str, Any]) -> List[str]:
        """Get parameters that depend on the given parameter."""
        dependents = []
        
        for name, param in self.parameters.items():
            if (param.dependency == param_name and 
                current_config.get(param_name) == param.dependency_value):
                dependents.append(name)
        
        return dependents
    
    def get_ui_config(self, category: Optional[str] = None, 
                     include_advanced: bool = False) -> Dict[str, Any]:
        """Get UI configuration for parameter display."""
        params = self.parameters
        
        if category:
            params = self.get_parameters_by_category(category)
        
        if not include_advanced:
            params = {name: param for name, param in params.items() 
                     if not param.advanced}
        
        ui_config = {
            "categories": self.get_categories(),
            "parameters": {},
            "dependencies": {}
        }
        
        for name, param in params.items():
            ui_config["parameters"][name] = {
                "type": param.parameter_type.value,
                "default": param.default,
                "min": param.min_value,
                "max": param.max_value,
                "step": param.step,
                "choices": param.choices,
                "description": param.description,
                "tooltip": param.tooltip,
                "category": param.category,
                "advanced": param.advanced
            }
            
            if param.dependency:
                ui_config["dependencies"][name] = {
                    "depends_on": param.dependency,
                    "value": param.dependency_value
                }
        
        return ui_config
    
    def create_processing_pipeline(self, preset_name: str) -> List[ProcessingStep]:
        """Create a processing pipeline from a preset."""
        preset = self.get_preset(preset_name)
        if not preset:
            raise ValueError(f"Preset '{preset_name}' not found")
        
        params = preset.parameters
        pipeline = []
        
        # Add resize step if max_dimension specified
        if "max_dimension" in params:
            pipeline.append(ProcessingStep(
                name="resize",
                operation="resize", 
                parameters={"max_dimension": params["max_dimension"]},
                description="Resize image for processing"
            ))
        
        # Add filtering step based on available parameters
        filter_params = {}
        if "gaussian_sigma" in params:
            filter_params = {"type": "gaussian", "sigma": params["gaussian_sigma"]}
        elif "bilateral_d" in params:
            filter_params = {
                "type": "bilateral",
                "d": params["bilateral_d"],
                "sigma_color": params["bilateral_sigma_color"],
                "sigma_space": params["bilateral_sigma_space"]
            }
        elif "median_kernel_size" in params:
            filter_params = {"type": "median", "kernel_size": params["median_kernel_size"]}
        elif "nlm_h" in params:
            filter_params = {
                "type": "non_local_means",
                "h": params["nlm_h"],
                "patch_size": params["nlm_patch_size"],
                "patch_distance": params["nlm_patch_distance"]
            }
        
        if filter_params:
            pipeline.append(ProcessingStep(
                name="denoise",
                operation="filter",
                parameters=filter_params,
                description="Apply noise reduction filter"
            ))
        
        # Add contrast enhancement if specified
        if "clahe_clip_limit" in params:
            pipeline.append(ProcessingStep(
                name="enhance_contrast",
                operation="contrast_enhance",
                parameters={
                    "clip_limit": params["clahe_clip_limit"],
                    "tile_grid_size": params["clahe_tile_grid_size"]
                },
                description="Enhance local contrast"
            ))
        
        # Add unsharp mask if specified
        if "unsharp_radius" in params:
            pipeline.append(ProcessingStep(
                name="sharpen",
                operation="unsharp_mask",
                parameters={
                    "radius": params["unsharp_radius"],
                    "amount": params["unsharp_amount"]
                },
                description="Sharpen image details"
            ))
        
        # Add thresholding step
        threshold_method = "adaptive_gaussian"  # default
        threshold_params = {
            "method": threshold_method,
            "block_size": params.get("adaptive_block_size", 11),
            "c": params.get("adaptive_c", 2.0)
        }
        
        pipeline.append(ProcessingStep(
            name="threshold",
            operation="threshold",
            parameters=threshold_params,
            description="Convert to binary image"
        ))
        
        # Add morphological operations
        if "morphology_kernel_size" in params:
            # Opening (noise removal)
            pipeline.append(ProcessingStep(
                name="clean_noise",
                operation="morphology",
                parameters={
                    "operation": "opening",
                    "kernel_size": params["morphology_kernel_size"],
                    "kernel_shape": params["morphology_kernel_shape"]
                },
                description="Remove noise spots"
            ))
            
            # Closing (fill gaps)
            pipeline.append(ProcessingStep(
                name="fill_gaps",
                operation="morphology", 
                parameters={
                    "operation": "closing",
                    "kernel_size": params["morphology_kernel_size"],
                    "kernel_shape": params["morphology_kernel_shape"]
                },
                description="Fill small gaps"
            ))
        
        return pipeline