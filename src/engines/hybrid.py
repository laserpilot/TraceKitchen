"""Hybrid tracing engine that automatically selects the best approach."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from .base import TracingEngine
from .centerline import CenterlineEngine
from .simple_centerline import SimpleCenterlineEngine
from .contour import ContourEngine
try:
    from .potrace import PotraceEngine
    POTRACE_AVAILABLE = True
except ImportError:
    POTRACE_AVAILABLE = False

try:
    from .autotrace import AutotraceEngine
    AUTOTRACE_AVAILABLE = True
except ImportError:
    AUTOTRACE_AVAILABLE = False

from utils.engine_comparison import EngineComparator


class HybridEngine(TracingEngine):
    """Hybrid engine that analyzes the image and selects the optimal tracing approach."""
    
    def __init__(self, **config):
        """Initialize hybrid engine with available sub-engines."""
        super().__init__(**config)
        self.comparator = EngineComparator()
        self._initialize_engines()
    
    def _initialize_engines(self):
        """Initialize available tracing engines."""
        self.available_engines = {}
        
        # Always available engines (ordered by preference for line drawings)
        self.available_engines['simple_centerline'] = SimpleCenterlineEngine  # Best for complex line drawings
        self.available_engines['centerline'] = CenterlineEngine
        self.available_engines['contour'] = ContourEngine
        
        # Optional engines
        if POTRACE_AVAILABLE:
            self.available_engines['potrace'] = PotraceEngine
        
        if AUTOTRACE_AVAILABLE:
            self.available_engines['autotrace'] = AutotraceEngine
        
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration parameters."""
        return {
            "selection_mode": "auto",  # "auto", "best_quality", "fastest", "compare_all"
            "quality_threshold": 0.7,  # Minimum quality score to accept
            "max_comparison_engines": 3,  # Maximum engines to compare in auto mode
            "prefer_speed": False,  # Prefer faster engines when quality is similar
            "enable_fallback": True,  # Fall back to centerline if all else fails
            "cache_analysis": True,  # Cache image analysis results
            # Sub-engine configurations
            "simple_centerline_config": {},  # Best for complex line drawings
            "centerline_config": {},
            "contour_config": {"contour_mode": "list"},  # Use list mode to capture nested shapes
            "potrace_config": {},
            "autotrace_config": {"centerline": True, "error_threshold": 2.0},
        }
    
    def trace(self, image: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Trace image using the best available engine.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of paths as coordinate sequences
        """
        config = {**self.get_default_config(), **self.config}
        
        if config["selection_mode"] == "compare_all":
            return self._trace_with_comparison(image, config)
        elif config["selection_mode"] in ["auto", "best_quality", "fastest"]:
            return self._trace_with_selection(image, config)
        else:
            # Default to centerline
            engine = self._create_engine("centerline", config)
            return engine.trace(image)
    
    def _trace_with_selection(self, image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Trace using automatic engine selection.
        
        Args:
            image: Input image
            config: Configuration parameters
            
        Returns:
            Traced paths
        """
        # Analyze image characteristics
        analysis = self.comparator.analyze_image_characteristics(image)
        recommended_engines = analysis['recommended_engines']
        
        # Limit number of engines to compare
        max_engines = config["max_comparison_engines"]
        engines_to_try = recommended_engines[:max_engines]
        
        # Ensure we have at least one engine
        if not engines_to_try:
            engines_to_try = ["simple_centerline"]  # Default to simple centerline for complex drawings
        
        # Filter by available engines
        available_engines = [name.lower().replace("engine", "") for name in engines_to_try 
                           if name.lower().replace("engine", "") in self.available_engines]
        
        if not available_engines:
            available_engines = ["simple_centerline"]
        
        best_result = None
        best_score = -1
        best_engine_name = None
        
        # Try engines in order of preference
        for engine_name in available_engines:
            try:
                engine = self._create_engine(engine_name, config)
                
                # Get metrics for this engine
                metrics = self.comparator.evaluate_engine(engine, image)
                score = self._calculate_selection_score(metrics, config)
                
                if score > best_score and metrics.num_paths > 0:
                    best_score = score
                    best_result = engine.trace(image)  # Re-trace to get actual paths
                    best_engine_name = engine_name
                    
                    # If quality is good enough, stop searching
                    if score >= config["quality_threshold"]:
                        break
                        
            except Exception as e:
                print(f"Warning: Engine {engine_name} failed: {e}")
                continue
        
        # Fallback to simple_centerline if nothing worked
        if best_result is None and config["enable_fallback"]:
            try:
                engine = self._create_engine("simple_centerline", config)
                best_result = engine.trace(image)
                best_engine_name = "simple_centerline"
            except Exception as e:
                print(f"Error: Even fallback engine failed: {e}")
                return []
        
        return best_result or []
    
    def _trace_with_comparison(self, image: np.ndarray, config: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
        """Trace using full engine comparison.
        
        Args:
            image: Input image
            config: Configuration parameters
            
        Returns:
            Traced paths from best engine
        """
        # Create all available engines
        engines = []
        for engine_name in self.available_engines:
            try:
                engine = self._create_engine(engine_name, config)
                engines.append(engine)
            except Exception as e:
                print(f"Warning: Could not create {engine_name} engine: {e}")
        
        if not engines:
            return []
        
        # Compare all engines
        results = self.comparator.compare_engines(engines, image)
        
        if not results:
            return []
        
        # Select best engine based on overall score
        best_engine_name = max(results.keys(), 
                             key=lambda name: self._calculate_selection_score(results[name], config))
        
        # Re-trace with the best engine to get final result
        try:
            # Convert engine class name to engine key (handle underscores)
            engine_key = best_engine_name.lower().replace("engine", "")
            # Fix specific mappings where underscores are needed
            if engine_key == "simplecenterline":
                engine_key = "simple_centerline"
            
            best_engine = self._create_engine(engine_key, config)
            return best_engine.trace(image)
        except Exception as e:
            print(f"Error re-tracing with best engine {best_engine_name}: Engine {engine_key} not available")
            return []
    
    def _create_engine(self, engine_name: str, config: Dict[str, Any]) -> TracingEngine:
        """Create an engine instance with appropriate configuration.
        
        Args:
            engine_name: Name of engine to create
            config: Configuration parameters
            
        Returns:
            Configured engine instance
        """
        engine_class = self.available_engines.get(engine_name)
        if not engine_class:
            raise ValueError(f"Engine {engine_name} not available")
        
        # Get engine-specific config
        engine_config_key = f"{engine_name}_config"
        engine_config = config.get(engine_config_key, {})
        
        return engine_class(**engine_config)
    
    def _calculate_selection_score(self, metrics, config: Dict[str, Any]) -> float:
        """Calculate score for engine selection.
        
        Args:
            metrics: Engine metrics
            config: Configuration parameters
            
        Returns:
            Selection score (higher is better)
        """
        if metrics.num_paths == 0:
            return 0.0
        
        # Base score from quality metrics
        base_score = (
            0.3 * metrics.smoothness_score +
            0.3 * (1.0 / (1.0 + metrics.efficiency_score)) +  # Lower efficiency is better
            0.2 * metrics.coverage_ratio +
            0.2 * (1.0 / (1.0 + metrics.processing_time))  # Faster is better
        )
        
        # Adjust based on selection mode
        selection_mode = config.get("selection_mode", "auto")
        
        if selection_mode == "fastest":
            # Heavily weight processing time
            speed_bonus = 0.5 * (1.0 / (1.0 + metrics.processing_time))
            base_score += speed_bonus
        elif selection_mode == "best_quality":
            # Heavily weight quality metrics
            quality_bonus = 0.3 * metrics.smoothness_score
            base_score += quality_bonus
        
        # Speed preference adjustment
        if config.get("prefer_speed", False):
            speed_adjustment = 0.2 * (1.0 / (1.0 + metrics.processing_time))
            base_score += speed_adjustment
        
        return base_score
    
    def compare_all_engines(self, image: np.ndarray) -> Dict[str, Any]:
        """Compare all available engines on the given image.
        
        Args:
            image: Input image to analyze
            
        Returns:
            Comparison results and analysis
        """
        # Create all available engines
        engines = []
        for engine_name in self.available_engines:
            try:
                engine = self._create_engine(engine_name, {})
                engines.append(engine)
            except Exception as e:
                print(f"Warning: Could not create {engine_name} engine: {e}")
        
        # Perform comparison
        results = self.comparator.compare_engines(engines, image)
        
        # Analyze image
        image_analysis = self.comparator.analyze_image_characteristics(image)
        
        # Generate report
        report = self.comparator.generate_comparison_report(results, image_analysis)
        
        return {
            "engine_metrics": results,
            "image_analysis": image_analysis,
            "report": report,
            "available_engines": list(self.available_engines.keys())
        }
    
    def suggest_best_engine(self, image: np.ndarray) -> Dict[str, Any]:
        """Suggest the best engine for the given image without full comparison.
        
        Args:
            image: Input image to analyze
            
        Returns:
            Engine suggestion and reasoning
        """
        # Analyze image characteristics
        analysis = self.comparator.analyze_image_characteristics(image)
        
        # Get recommended engines
        recommended = analysis['recommended_engines']
        
        # Filter by available engines
        available_recommended = [name for name in recommended 
                               if name.lower().replace("engine", "") in self.available_engines]
        
        if not available_recommended:
            available_recommended = ["SimpleCenterlineEngine"]
        
        best_engine = available_recommended[0]
        
        return {
            "recommended_engine": best_engine,
            "image_type": analysis['image_type'],
            "reasoning": f"Image classified as '{analysis['image_type']}', best suited for {best_engine}",
            "alternatives": available_recommended[1:3],  # Up to 2 alternatives
            "image_stats": {
                "components": analysis['num_components'],
                "foreground_ratio": analysis['foreground_ratio']
            }
        }
    
    def get_engine_info(self) -> Dict[str, str]:
        """Get information about this engine."""
        available_list = ", ".join(self.available_engines.keys())
        return {
            "name": self.__class__.__name__,
            "description": f"Intelligent hybrid engine with automatic selection from: {available_list}",
            "version": "1.0.0"
        }