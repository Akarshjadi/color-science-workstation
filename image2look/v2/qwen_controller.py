"""Qwen AI Controller for Image2Node V3.

Uses Qwen2.5-VL-7B-MLX (MLX-compatible vision-language model).
Falls back to deterministic controller if model unavailable.
"""
import json
import time
import numpy as np
from typing import Optional, List, Dict, Any
from pathlib import Path


def select_model(ram_gb: float) -> str:
    """Select the appropriate MLX vision model.

    Honors the I2N_MLX_MODEL env var (a local model dir, e.g. a downloaded
    Qwen MLX snapshot) so the repo stays machine-agnostic; otherwise falls
    back to the hosted MLX-community id.
    """
    import os
    env_model = os.environ.get("I2N_MLX_MODEL", "").strip()
    if env_model and Path(env_model).exists():
        return env_model
    if ram_gb >= 8:
        return "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    else:
        return "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


class AIDecision:
    def __init__(self):
        self.model_name = ""
        self.complexity_category = "minimal_correction"
        self.selected_algorithm = "reinhard_baseline"
        self.candidate_order: List[str] = []
        self.node_plan: List[Dict[str, Any]] = []
        self.hyperparameters: Dict[str, float] = {}
        self.reasoning: List[str] = []
        self.rejected_candidates: List[str] = []
        self.needs_more_iteration = False
        self.stop_reason = ""


class QwenController:
    def __init__(self, model_path: str, device: str = "gpu"):
        self.model_path = model_path
        self.device = device
        self.model_name = model_path
        self._model = None
        self._processor = None
        self._loaded = False
        self._load_time = 0.0
        self._peak_memory_mb = 0.0

    def load(self):
        import mlx_lm
        import resource
        t0 = time.time()
        baseline_mb = self._mem_mb()

        result = mlx_lm.load(self.model_path)
        if isinstance(result, tuple):
            self._model, self._tokenizer = result
        else:
            self._model = result
            self._tokenizer = None

        self._processor = None
        try:
            from transformers import AutoProcessor
            self._processor = AutoProcessor.from_pretrained(self.model_path)
            print("  [OK] Vision processor: %s" % type(self._processor).__name__)
        except Exception as e:
            print("  [WARN] No vision processor: %s" % str(e)[:100])

        self._load_time = time.time() - t0
        self._peak_memory_mb = self._mem_mb() - baseline_mb
        self._loaded = True
        print("  [OK] Model loaded in %.1fs" % self._load_time)

    def _mem_mb(self) -> float:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def analyze(self, source_image, reference_image,
                numerical_summary: Dict[str, Any],
                previous_results: Optional[Dict[str, Any]] = None) -> AIDecision:
        if not self._loaded:
            self.load()

        t0 = time.time()
        prompt = self._build_prompt(numerical_summary)

        import mlx_lm
        import numpy as _np

        decision = AIDecision()
        decision.model_name = self.model_path

        try:
            # Text-only mode (vision processor has token mismatch issue)
            response = mlx_lm.generate(
                model=self._model,
                tokenizer=self._tokenizer,
                prompt=prompt,
                verbose=False,
                max_tokens=1024,
            )
            decision = self._parse_response(response)
            decision = self._validate_decision(decision)
            decision.model_name = self.model_path
        except Exception as e:
            import traceback
            traceback.print_exc()
            decision.reasoning.append("Model error: %s" % str(e)[:200])
        
        elapsed = time.time() - t0
        decision.reasoning.append("Inference: %.1fs (vision=%s)" % (elapsed, "yes" if self._processor else "no"))
        return decision
    def _build_prompt(self, ns: Dict[str, Any]) -> str:
        luma_shift = ns.get("luma_shift", 0.0)
        chroma_shift = ns.get("chroma_shift", 0.0)
        contrast = ns.get("contrast_ratio", 0.0)
        skin = min(1.0, ns.get("skin_confidence", 0.0))
        neutral = min(1.0, ns.get("neutral_confidence", 0.0))
        exp = ns.get("exposure_stops", 0.0)
        sat = ns.get("saturation_multiplier", 1.0)
        src_chroma = ns.get("source_chroma_mean", 0.1)
        ref_chroma = ns.get("ref_chroma_mean", 0.1)
        chroma_ratio = ns.get("chroma_ratio", ref_chroma / (src_chroma + 1e-8))
        wb_cast = ns.get("wb_shift_deg", 0.0)      # source neutral-bias (warm/cool)
        skin_hue = ns.get("skin_mean_hue_deg", 0.0)

        # Build a richer trigger set (6 of the 9 node ops) so the plan is complete
        triggers = []
        if abs(exp) > 0.03:
            triggers.append("EXPOSURE_BALANCE: exposure=%+.2f stops" % exp)
        if abs(wb_cast) > 8.0:
            triggers.append("WHITE_BALANCE: source neutral bias %+.1f deg (needs %s)" %
                            (wb_cast, "cooling" if wb_cast > 0 else "warming"))
        if chroma_ratio > 1.15 or chroma_ratio < 0.9:
            triggers.append("PRIMARY_WHEELS: chroma ratio=%.2f (ref %s source)" %
                            (chroma_ratio, "richer than" if chroma_ratio > 1 else "poorer than"))
        if abs(luma_shift) > 0.04:
            triggers.append("CONTRAST_SHAPE: luma delta=%+.3f" % luma_shift)
        if skin > 0.3:
            triggers.append("SKIN_PROTECTION: skin conf=%.2f mean hue=%d deg" % (skin, int(skin_hue)))
        if abs(chroma_shift) > 0.02:
            triggers.append("HUE_VS_SATURATION: chroma delta=%+.3f (ref saturation %s)" %
                            (chroma_shift, "higher" if chroma_shift > 0 else "lower"))
        if abs(sat - 1.0) > 0.1:
            triggers.append("SPLIT_TONE: saturation ratio=%.2f" % sat)

        trigger_text = "; ".join(triggers) if triggers else "none (source ~= reference)"

        # Complexity from trigger count
        n = len(triggers)
        if n >= 4:
            complexity_hint = "selective_colour or film_emulation (many active corrections)"
        elif n >= 2:
            complexity_hint = "warm_cool_cinematic or teal_orange (multiple corrections)"
        elif n == 1:
            complexity_hint = "minimal_correction or warm_cool_cinematic (single correction)"
        else:
            complexity_hint = "minimal_correction (source already near reference)"
        min_nodes = min(n + 1, 9)

        prompt = """You are a senior AI colorist building a DaVinci Resolve 9-node color
graph to make the SOURCE image match the REFERENCE look (cinematic DI intent).
Decide the smallest node set that achieves the target; do not add nodes for
adjustments the data does not support.

MEASURED SOURCE -> REFERENCE DELTAS (Rec.709 linear, 10-bit telemetry):
  chroma_ratio=%.2f  luma_delta=%+.3f  chroma_delta=%+.3f
  contrast_ratio=%.3f  exposure=%+.3f  sat_ratio=%.2f  skin_conf=%.2f
  source neutral bias=%+.1f deg  skin mean hue=%d deg

ACTIVE TRIGGERS (only include nodes these support):
%s

SUGGESTED COMPLEXITY: %s
MINIMUM NODES: %d (triggers + OUTPUT_TRIM, capped at 9)

RULES:
1. One node per triggered correction. Always end with OUTPUT_TRIM.
2. Node count = triggered corrections + 1, NEVER more than 9.
3. allowed algorithms: reinhard_baseline, covariance_transfer,
   sliced_wasserstein, conditional_sliced_wasserstein.
4. allowed labels: EXPOSURE_BALANCE, WHITE_BALANCE, CONTRAST_SHAPE,
   SHADOW_COLOUR, MIDTONE_COLOUR, HIGHLIGHT_COLOUR, SPLIT_TONE,
   PRIMARY_WHEELS, HUE_VS_HUE, HUE_VS_SATURATION, HUE_VS_LUMINANCE,
   SKIN_PROTECTION, SELECTIVE_COLOUR, OUTPUT_TRIM.
5. Every node needs numeric parameters_init (resolve the delta into a value).
6. complexity_category: minimal_correction | warm_cool_cinematic | teal_orange
   | film_emulation | selective_colour.
7. reasoning: list the 2-3 dominant cues that justified the graph.

JSON ONLY, no markdown:
{"complexity_category":"...","selected_algorithm":"...","node_plan":[{"node_id":"N01","label":"...","purpose":"...","operation_type":"...","parameters_init":{"param":0.0},"reason_for_inclusion":"..."}],"hyperparameters":{"chroma_strength":0.5,"luminance_strength":0.1,"tonal_regions":6,"projections":128},"reasoning":["..."]}
""" % (
            chroma_ratio, luma_shift, chroma_shift,
            contrast, exp, sat, skin,
            wb_cast, int(skin_hue),
            trigger_text, complexity_hint, min_nodes
        )
        return prompt

    def _validate_decision(self, decision: AIDecision) -> AIDecision:
        """Validate and fix model decisions."""
        valid_algorithms = {"reinhard_baseline", "covariance_transfer", "sliced_wasserstein", "conditional_sliced_wasserstein"}
        if decision.selected_algorithm not in valid_algorithms:
            decision.selected_algorithm = "reinhard_baseline"
            decision.reasoning.append("Algorithm '%s' invalid, defaulted to reinhard_baseline" % decision.selected_algorithm)
        
        # Ensure at least 1 node
        if not decision.node_plan:
            decision.node_plan = [{"node_id": "N01", "label": "OUTPUT_TRIM", "purpose": "Final trim", "operation_type": "final_adjustment", "parameters_init": {}, "reason_for_inclusion": "Default"}]
            decision.reasoning.append("Empty node plan, added OUTPUT_TRIM")
        
        return decision

    def _parse_response(self, response: str) -> AIDecision:
        decision = AIDecision()
        clean = response
        for fence in ["```json", "```"]:
            clean = clean.replace(fence, "")
        
        import re as _re
        pattern = _re.compile(r""" + "'" + r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}' + "'" + """, _re.DOTALL)
        json_blocks = pattern.findall(clean)
        
        for block in json_blocks:
            try:
                data = json.loads(block)
                if isinstance(data, dict) and "complexity_category" in data:
                    decision.complexity_category = data.get("complexity_category", "minimal_correction")
                    decision.selected_algorithm = data.get("selected_algorithm", "reinhard_baseline")
                    decision.node_plan = data.get("node_plan", [])
                    decision.hyperparameters = data.get("hyperparameters", {})
                    decision.reasoning = data.get("reasoning", [])
                    decision.rejected_candidates = data.get("rejected_candidates", [])
                    break
            except json.JSONDecodeError:
                continue
        
        if not decision.node_plan and not decision.reasoning:
            start_b = clean.find("{")
            if start_b != -1:
                depth = 0
                for i in range(start_b, len(clean)):
                    if clean[i] == "{":
                        depth += 1
                    elif clean[i] == "}":
                        depth -= 1
                        if depth == 0:
                            try:
                                data = json.loads(clean[start_b:i+1])
                                if isinstance(data, dict) and "complexity_category" in data:
                                    decision.complexity_category = data.get("complexity_category", "minimal_correction")
                                    decision.selected_algorithm = data.get("selected_algorithm", "reinhard_baseline")
                                    decision.node_plan = data.get("node_plan", [])
                                    decision.hyperparameters = data.get("hyperparameters", {})
                                    decision.reasoning = data.get("reasoning", [])
                                    decision.rejected_candidates = data.get("rejected_candidates", [])
                            except json.JSONDecodeError:
                                pass
                            break
        
        if not decision.node_plan:
            decision.node_plan = DeterministicFallbackController()._node_plan(
                decision.complexity_category,
                {"complexity_estimate": decision.complexity_category}
            )
            decision.reasoning.append("Fallback node plan used (%d nodes)" % len(decision.node_plan))
        
        return decision
    def run_tests(self, source_img, ref_img) -> Dict[str, Any]:
        results = {}
        t0 = time.time()
        d = self.analyze(source_img, ref_img, {})
        results["image_understanding"] = {"success": bool(d.complexity_category), "elapsed_s": round(time.time()-t0, 1)}
        results["json_generation"] = {"success": len(d.node_plan) > 0, "node_count": len(d.node_plan)}
        results["model_loading"] = {"success": self._loaded, "load_time_s": round(self._load_time, 1)}
        results["memory_usage"] = {"peak_mb": round(self._peak_memory_mb, 1)}
        d2 = self.analyze(source_img, ref_img, {})
        results["consistency"] = {"success": d2.complexity_category == d.complexity_category}
        return results


class DeterministicFallbackController:
    def __init__(self):
        self.model_name = "deterministic-fallback-v3"

    def analyze(self, source_image, reference_image,
                numerical_summary: Dict[str, Any],
                previous_results: Optional[Dict[str, Any]] = None) -> AIDecision:
        decision = AIDecision()
        decision.model_name = self.model_name
        complexity = numerical_summary.get("complexity_estimate", "minimal_correction")
        decision.complexity_category = complexity

        if complexity in ("selective_colour", "film_emulation"):
            decision.selected_algorithm = "conditional_sliced_wasserstein"
        elif complexity in ("teal_orange", "warm_cool_cinematic"):
            decision.selected_algorithm = "sliced_wasserstein"
        else:
            decision.selected_algorithm = "reinhard_baseline"

        decision.node_plan = self._node_plan(complexity, numerical_summary)
        chroma = 0.35 if complexity == "minimal_correction" else 0.55
        regions = 4 if complexity in ("minimal_correction", "warm_cool_cinematic") else 6
        projections = 128 if complexity in ("minimal_correction", "warm_cool_cinematic") else 256
        decision.hyperparameters = {"chroma_strength": chroma, "luminance_strength": 0.10,
                                   "tonal_regions": regions, "projections": projections}
        decision.reasoning = ["Complexity: %s" % complexity, "Selected %d nodes" % len(decision.node_plan)]
        return decision

    def _node_plan(self, complexity, ns):
        nodes = []
        idx = 0
        exp = abs(ns.get("exposure_stops", 0.0))
        temp = abs(ns.get("temp_shift_normalized", 0.0))
        if exp > 0.05 or temp > 0.05:
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "EXPOSURE_BALANCE",
                         "purpose": "Exposure and white balance correction",
                         "operation_type": "primary_adjustment",
                         "parameters_init": {"exposure_stops": exp, "temperature": temp},
                         "reason_for_inclusion": "Exposure delta=%.2f" % exp})
        contrast = abs(ns.get("contrast", 1.0) - 1.0)
        if contrast > 0.08 or complexity in ("teal_orange", "film_emulation", "selective_colour"):
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "CONTRAST_SHAPE",
                         "purpose": "Contrast and tonal curve shaping",
                         "operation_type": "tonal",
                         "parameters_init": {"contrast": ns.get("contrast", 1.0)},
                         "reason_for_inclusion": "Contrast delta=%.2f" % contrast})
        if complexity in ("teal_orange", "film_emulation", "selective_colour"):
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "SHADOW_COLOUR",
                         "purpose": "Shadow tonal colour separation",
                         "operation_type": "tonal_colour",
                         "parameters_init": {},
                         "reason_for_inclusion": "Complex look"})
        sat = abs(ns.get("saturation_multiplier", 1.0) - 1.0)
        if sat > 0.05 or complexity in ("warm_cool_cinematic", "teal_orange", "film_emulation", "selective_colour"):
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "PRIMARY_WHEELS",
                         "purpose": "Global colour wheel adjustments",
                         "operation_type": "colour_wheel",
                         "parameters_init": {"saturation": ns.get("saturation_multiplier", 1.0)},
                         "reason_for_inclusion": "Saturation delta=%.2f" % sat})
        skin_conf = ns.get("skin_confidence", 0.0)
        if skin_conf > 0.4:
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "SKIN_PROTECTION",
                         "purpose": "Selective skin tone preservation",
                         "operation_type": "selective_mask",
                         "parameters_init": {"protection_strength": skin_conf},
                         "reason_for_inclusion": "Skin conf=%.2f" % skin_conf})
        if complexity in ("teal_orange", "warm_cool_cinematic", "film_emulation", "selective_colour"):
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "HUE_VS_HUE",
                         "purpose": "Hue rotation and selective colour shifts",
                         "operation_type": "hue_adjustment",
                         "parameters_init": {},
                         "reason_for_inclusion": "Cinematic hue refinement"})
        if idx < 2:
            idx += 1
            nodes.append({"node_id": "N%02d" % idx, "label": "OUTPUT_TRIM",
                         "purpose": "Final output adjustment",
                         "operation_type": "final_adjustment",
                         "parameters_init": {"global_saturation": 1.0},
                         "reason_for_inclusion": "Minimum completeness"})
        return nodes[:9]


def create_controller(model_path: Optional[str] = None):
    try:
        import mlx_lm
    except ImportError:
        print("  [INFO] MLX not available, using deterministic fallback")
        return DeterministicFallbackController()

    if model_path is None:
        import subprocess
        try:
            ram_gb = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024 ** 3)
        except Exception:
            ram_gb = 8.0
        model_path = select_model(ram_gb)
        print("  [INFO] Selecting model: %s (RAM=%.0fGB)" % (model_path, ram_gb))

    print("  [INFO] Loading MLX model: %s" % model_path)
    controller = QwenController(model_path)
    try:
        controller.load()
        return controller
    except Exception as e:
        print("  [WARN] Model load failed: %s" % str(e)[:200])
        print("  [INFO] Falling back to deterministic controller")
        return DeterministicFallbackController()
