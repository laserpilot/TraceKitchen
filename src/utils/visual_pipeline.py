"""Visual processing pipeline with step-by-step preview and interactive controls."""

from typing import List, Dict, Any, Optional, Tuple, Callable
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
from dataclasses import dataclass, asdict
import json

from preprocessing.image_prep import AdvancedImagePreprocessor, ProcessingStep, ProcessingResult


@dataclass
class PipelineVisualization:
    """Visual representation of a processing pipeline step."""
    step_name: str
    input_image: np.ndarray
    output_image: np.ndarray
    parameters: Dict[str, Any]
    quality_metrics: Dict[str, float]
    processing_time: float
    description: str
    
    
class VisualPipelineProcessor:
    """Processes images through a visual pipeline with step-by-step preview."""
    
    def __init__(self):
        """Initialize visual pipeline processor."""
        self.preprocessor = AdvancedImagePreprocessor()
        self.visualizations: List[PipelineVisualization] = []
        self.current_image: Optional[np.ndarray] = None
        self.original_image: Optional[np.ndarray] = None
        
    def load_image(self, image: np.ndarray) -> None:
        """Load image for processing."""
        self.original_image = image.copy()
        self.current_image = image.copy()
        self.visualizations = []
    
    def load_preset(self, preset_name: str) -> List[Dict[str, Any]]:
        """Load preprocessing preset and return pipeline summary."""
        self.preprocessor.load_preset(preset_name)
        return self.preprocessor.get_pipeline_summary()
    
    def get_available_presets(self) -> List[str]:
        """Get list of available presets."""
        return list(self.preprocessor.presets.keys())
    
    def process_pipeline_visual(self, image: np.ndarray, 
                               pipeline: Optional[List[ProcessingStep]] = None) -> List[PipelineVisualization]:
        """Process pipeline with full visual tracking."""
        if pipeline:
            self.preprocessor.processing_pipeline = pipeline
            
        self.load_image(image)
        current_image = image.copy()
        
        self.visualizations = []
        
        for i, step in enumerate(self.preprocessor.processing_pipeline):
            if not step.enabled:
                continue
            
            input_image = current_image.copy()
            
            # Process single step
            step_results = self._process_single_step(current_image, step)
            
            if step_results:
                output_image = step_results.image
                
                # Create visualization
                viz = PipelineVisualization(
                    step_name=step.name,
                    input_image=input_image,
                    output_image=output_image,
                    parameters=step_results.parameters_used,
                    quality_metrics=step_results.quality_metrics or {},
                    processing_time=step_results.processing_time,
                    description=step.description
                )
                
                self.visualizations.append(viz)
                current_image = output_image
        
        return self.visualizations
    
    def _process_single_step(self, image: np.ndarray, step: ProcessingStep) -> Optional[ProcessingResult]:
        """Process a single step and return result."""
        import time
        start_time = time.time()
        
        try:
            # Apply the processing step
            if step.operation == "resize":
                output_image = self.preprocessor._apply_resize(image, **step.parameters)
            elif step.operation == "filter":
                filter_params = step.parameters.copy()
                filter_type = filter_params.pop("type")
                output_image = self.preprocessor.apply_filter(image, filter_type, **filter_params)
            elif step.operation == "threshold":
                threshold_params = step.parameters.copy()
                method = threshold_params.pop("method")
                output_image = self.preprocessor.apply_advanced_threshold(image, method, **threshold_params)
            elif step.operation == "morphology":
                morphology_params = step.parameters.copy()
                operation = morphology_params.pop("operation")
                output_image = self.preprocessor.apply_morphology(image, operation, **morphology_params)
            elif step.operation == "contrast_enhance":
                output_image = self.preprocessor.apply_contrast_enhancement(image, **step.parameters)
            elif step.operation == "unsharp_mask":
                output_image = self.preprocessor.apply_unsharp_mask(image, **step.parameters)
            else:
                return None
            
            processing_time = time.time() - start_time
            quality_metrics = self.preprocessor._calculate_quality_metrics(output_image, step.operation)
            
            return ProcessingResult(
                image=output_image,
                step_name=step.name,
                processing_time=processing_time,
                parameters_used=step.parameters.copy(),
                quality_metrics=quality_metrics
            )
            
        except Exception as e:
            print(f"Error processing step '{step.name}': {e}")
            return None
    
    def get_step_comparison(self, step_index: int) -> Optional[Dict[str, Any]]:
        """Get before/after comparison for a specific step."""
        if step_index >= len(self.visualizations):
            return None
            
        viz = self.visualizations[step_index]
        
        return {
            "step_name": viz.step_name,
            "description": viz.description,
            "input_image": self._array_to_base64(viz.input_image),
            "output_image": self._array_to_base64(viz.output_image),
            "parameters": viz.parameters,
            "metrics": viz.quality_metrics,
            "processing_time": viz.processing_time
        }
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get summary of entire pipeline processing."""
        if not self.visualizations:
            return {}
        
        total_time = sum(viz.processing_time for viz in self.visualizations)
        
        # Track quality progression
        quality_progression = []
        for viz in self.visualizations:
            quality_progression.append({
                "step": viz.step_name,
                "contrast": viz.quality_metrics.get("contrast", 0),
                "edge_density": viz.quality_metrics.get("edge_density", 0),
                "foreground_ratio": viz.quality_metrics.get("foreground_ratio", 0)
            })
        
        return {
            "total_steps": len(self.visualizations),
            "total_time": total_time,
            "quality_progression": quality_progression,
            "final_image": self._array_to_base64(self.visualizations[-1].output_image),
            "original_image": self._array_to_base64(self.original_image) if self.original_image is not None else None
        }
    
    def get_parameter_ranges(self, operation: str) -> Dict[str, Dict[str, Any]]:
        """Get valid parameter ranges for different operations."""
        ranges = {
            "filter": {
                "gaussian": {
                    "sigma": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0, "description": "Blur amount"}
                },
                "bilateral": {
                    "d": {"min": 3, "max": 15, "step": 2, "default": 9, "description": "Neighborhood diameter"},
                    "sigma_color": {"min": 10, "max": 150, "step": 5, "default": 75, "description": "Color difference sensitivity"},
                    "sigma_space": {"min": 10, "max": 150, "step": 5, "default": 75, "description": "Spatial distance sensitivity"}
                },
                "median": {
                    "kernel_size": {"min": 3, "max": 15, "step": 2, "default": 5, "description": "Filter size (odd numbers only)"}
                },
                "non_local_means": {
                    "h": {"min": 0.01, "max": 0.3, "step": 0.01, "default": 0.1, "description": "Filter strength"},
                    "patch_size": {"min": 3, "max": 11, "step": 2, "default": 7, "description": "Patch size"},
                    "patch_distance": {"min": 5, "max": 21, "step": 2, "default": 11, "description": "Search window size"}
                }
            },
            "threshold": {
                "adaptive_mean": {
                    "block_size": {"min": 3, "max": 31, "step": 2, "default": 11, "description": "Block size (odd numbers only)"},
                    "c": {"min": -10, "max": 10, "step": 1, "default": 2, "description": "Constant subtracted from mean"}
                },
                "adaptive_gaussian": {
                    "block_size": {"min": 3, "max": 31, "step": 2, "default": 11, "description": "Block size (odd numbers only)"},
                    "c": {"min": -10, "max": 10, "step": 1, "default": 2, "description": "Constant subtracted from mean"}
                }
            },
            "morphology": {
                "all_operations": {
                    "kernel_size": {"min": 1, "max": 15, "step": 1, "default": 3, "description": "Kernel size"},
                    "kernel_shape": {"options": ["ellipse", "rectangle", "cross"], "default": "ellipse", "description": "Kernel shape"}
                }
            },
            "contrast_enhance": {
                "clip_limit": {"min": 1.0, "max": 8.0, "step": 0.1, "default": 2.0, "description": "Clipping limit"},
                "tile_grid_size": {"options": [(4,4), (8,8), (16,16)], "default": (8,8), "description": "Grid size"}
            },
            "unsharp_mask": {
                "radius": {"min": 0.5, "max": 5.0, "step": 0.1, "default": 1.0, "description": "Blur radius"},
                "amount": {"min": 0.1, "max": 2.0, "step": 0.1, "default": 1.0, "description": "Enhancement strength"}
            }
        }
        
        return ranges.get(operation, {})
    
    def create_custom_step(self, name: str, operation: str, parameters: Dict[str, Any], 
                          description: str = "") -> ProcessingStep:
        """Create a custom processing step."""
        return ProcessingStep(
            name=name,
            operation=operation,
            parameters=parameters,
            enabled=True,
            description=description
        )
    
    def update_pipeline_step(self, step_index: int, parameters: Dict[str, Any]) -> bool:
        """Update parameters of a specific pipeline step."""
        if step_index >= len(self.preprocessor.processing_pipeline):
            return False
        
        # Update the step parameters
        step = self.preprocessor.processing_pipeline[step_index]
        step.parameters.update(parameters)
        
        return True
    
    def reprocess_from_step(self, step_index: int) -> List[PipelineVisualization]:
        """Reprocess pipeline starting from a specific step."""
        if not self.original_image is not None:
            return []
        
        # Get image from previous step or original
        if step_index == 0:
            start_image = self.original_image.copy()
        else:
            start_image = self.visualizations[step_index - 1].output_image.copy()
        
        # Process from this step onwards
        remaining_steps = self.preprocessor.processing_pipeline[step_index:]
        
        current_image = start_image
        new_visualizations = []
        
        for step in remaining_steps:
            if not step.enabled:
                continue
            
            input_image = current_image.copy()
            step_result = self._process_single_step(current_image, step)
            
            if step_result:
                viz = PipelineVisualization(
                    step_name=step.name,
                    input_image=input_image,
                    output_image=step_result.image,
                    parameters=step_result.parameters_used,
                    quality_metrics=step_result.quality_metrics or {},
                    processing_time=step_result.processing_time,
                    description=step.description
                )
                
                new_visualizations.append(viz)
                current_image = step_result.image
        
        # Update visualizations from the changed step onwards
        self.visualizations = self.visualizations[:step_index] + new_visualizations
        
        return self.visualizations
    
    def export_pipeline_config(self) -> str:
        """Export current pipeline configuration as JSON."""
        pipeline_config = {
            "pipeline": [
                {
                    "name": step.name,
                    "operation": step.operation,
                    "parameters": step.parameters,
                    "enabled": step.enabled,
                    "description": step.description
                }
                for step in self.preprocessor.processing_pipeline
            ]
        }
        
        return json.dumps(pipeline_config, indent=2)
    
    def import_pipeline_config(self, config_json: str) -> bool:
        """Import pipeline configuration from JSON."""
        try:
            config = json.loads(config_json)
            pipeline = []
            
            for step_config in config["pipeline"]:
                step = ProcessingStep(
                    name=step_config["name"],
                    operation=step_config["operation"],
                    parameters=step_config["parameters"],
                    enabled=step_config.get("enabled", True),
                    description=step_config.get("description", "")
                )
                pipeline.append(step)
            
            self.preprocessor.processing_pipeline = pipeline
            return True
            
        except Exception as e:
            print(f"Error importing pipeline config: {e}")
            return False
    
    def _array_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy array to base64 string for web display."""
        if len(image.shape) == 2:
            # Grayscale image
            pil_image = Image.fromarray(image, mode='L')
        else:
            # Color image
            pil_image = Image.fromarray(image, mode='RGB')
        
        buffer = BytesIO()
        pil_image.save(buffer, format='PNG')
        
        # Encode to base64
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    
    def get_processing_tree(self) -> Dict[str, Any]:
        """Get hierarchical view of processing operations."""
        tree = {
            "name": "Image Processing Pipeline",
            "children": []
        }
        
        category_map = {
            "resize": "Image Preparation",
            "filter": "Noise Reduction", 
            "threshold": "Binarization",
            "morphology": "Shape Processing",
            "contrast_enhance": "Enhancement",
            "unsharp_mask": "Enhancement"
        }
        
        # Group steps by category
        categories = {}
        for step in self.preprocessor.processing_pipeline:
            category = category_map.get(step.operation, "Other")
            if category not in categories:
                categories[category] = []
            categories[category].append({
                "name": step.name,
                "operation": step.operation,
                "description": step.description,
                "enabled": step.enabled,
                "parameters": step.parameters
            })
        
        # Build tree structure
        for category_name, steps in categories.items():
            category_node = {
                "name": category_name,
                "children": steps
            }
            tree["children"].append(category_node)
        
        return tree
    
    def get_quality_analysis(self) -> Dict[str, Any]:
        """Analyze quality progression through the pipeline."""
        if not self.visualizations:
            return {}
        
        analysis = {
            "step_improvements": [],
            "overall_change": {},
            "recommendations": []
        }
        
        # Analyze step-by-step improvements
        for i, viz in enumerate(self.visualizations):
            if i == 0:
                # Compare with original
                prev_metrics = self.preprocessor._calculate_quality_metrics(viz.input_image, "original")
            else:
                prev_metrics = self.visualizations[i-1].quality_metrics
            
            current_metrics = viz.quality_metrics
            
            improvement = {}
            for metric, value in current_metrics.items():
                if metric in prev_metrics:
                    change = value - prev_metrics[metric]
                    improvement[metric] = {
                        "before": prev_metrics[metric],
                        "after": value,
                        "change": change,
                        "improvement": change > 0 if metric in ["contrast", "edge_density"] else change < 0
                    }
            
            analysis["step_improvements"].append({
                "step": viz.step_name,
                "improvements": improvement
            })
        
        # Overall analysis
        if self.visualizations:
            first_metrics = self.preprocessor._calculate_quality_metrics(self.visualizations[0].input_image, "original")
            final_metrics = self.visualizations[-1].quality_metrics
            
            for metric in final_metrics:
                if metric in first_metrics:
                    change = final_metrics[metric] - first_metrics[metric]
                    analysis["overall_change"][metric] = {
                        "original": first_metrics[metric],
                        "final": final_metrics[metric],
                        "change": change,
                        "change_percent": (change / (first_metrics[metric] + 1e-6)) * 100
                    }
        
        return analysis