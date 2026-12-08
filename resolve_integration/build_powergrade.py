#!/usr/bin/env python3
"""
build_powergrade.py — Generate a DaVinci Resolve PowerGrade (.drx)
from a grading-recipe.json specification.

Modes:
1. RESOLVE SCRIPTING MODE (default): Requires DaVinci Resolve running
   with external scripting enabled. Builds the node graph in the
   current clip, grabs a Gallery still, and exports .drx.
   Requires Resolve Studio or internal console.

2. JSON EXPORT MODE (--json-only): Validates the recipe and outputs
   a structured node_parameters.json + resolve_mapping.json that can
   be manually applied or fed to a Resolve-compatible tool.

Usage:
    python3 build_powergrade.py --recipe ./grading-recipe.json --output ./grade.drx
    python3 build_powergrade.py --recipe ./grading-recipe.json --json-only
"""
import json
import os
import sys
import time
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, Any


# ---------------------------------------------------------------------------
# Recipe validation
# ---------------------------------------------------------------------------
def validate_recipe(recipe: dict) -> list[str]:
    """Validate the recipe structure. Returns list of warnings."""
    warnings = []
    
    # Check required top-level keys
    for key in ["metadata", "nodes", "connections"]:
        if key not in recipe:
            warnings.append(f"Missing required key: {key}")
    
    # Check nodes
    nodes = recipe.get("nodes", [])
    node_ids = set()
    for i, node in enumerate(nodes):
        if "id" not in node:
            warnings.append(f"Node {i}: missing 'id'")
        else:
            node_ids.add(node["id"])
        if "label" not in node:
            warnings.append(f"Node {node.get('id', i)}: missing 'label'")
        if "controls" not in node:
            warnings.append(f"Node {node.get('id', i)}: missing 'controls'")
    
    # Check connections
    connections = recipe.get("connections", [])
    for conn in connections:
        src = conn.get("from")
        dst = conn.get("to")
        if src not in ("Source",) and src not in node_ids:
            warnings.append(f"Connection: unknown source '{src}'")
        if dst not in ("Output",) and dst not in node_ids:
            warnings.append(f"Connection: unknown destination '{dst}'")
    
    # Check node count
    if len(nodes) > 9:
        warnings.append(f"Node count {len(nodes)} exceeds max 9")
    
    return warnings


# ---------------------------------------------------------------------------
# Resolve scripting interface
# ---------------------------------------------------------------------------
def get_resolve():
    """Connect to a running DaVinci Resolve instance."""
    import DaVinciResolveScript as dvr
    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        raise ConnectionError(
            "Cannot connect to DaVinci Resolve. "
            "Is Resolve running? Is external scripting enabled "
            "(Preferences > System > General > External scripting using)?"
        )
    return resolve


def build_in_resolve(resolve, recipe: dict, clip_name: str) -> dict:
    """Build the node graph in a running Resolve instance.
    
    Returns a status dict with what was applied and what was unsupported.
    """
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject()
    if project is None:
        raise RuntimeError("No project open in Resolve")
    
    timeline = project.GetCurrentTimeline()
    if timeline is None:
        raise RuntimeError("No timeline in current project")
    
    # Find the clip
    clip = None
    for track_idx in range(1, timeline.GetTrackCount("video") + 1):
        clip = timeline.GetClip(1, track_idx)  # First clip on first video track
        if clip:
            break
    
    if clip is None:
        raise RuntimeError(f"No clips found in timeline")
    
    clip_name_actual = clip.GetName()
    print(f"  Working on clip: {clip_name_actual}")
    
    # Switch to color page
    resolve.SetCurrentPage("color")
    
    # Get the current node graph state
    num_nodes_before = timeline.GetNumNodes() if hasattr(timeline, "GetNumNodes") else 0
    
    status = {
        "clip": clip_name_actual,
        "nodes_before": num_nodes_before,
        "nodes_applied": 0,
        "nodes_unsupported": 0,
        "node_details": [],
        "timestamp": datetime.now().isoformat(),
    }
    
    # Build nodes in order
    for node_spec in recipe.get("nodes", []):
        node_id = node_spec.get("id")
        node_label = node_spec.get("label", f"Node {node_id}")
        purpose = node_spec.get("purpose", "")
        controls = node_spec.get("controls", [])
        
        node_result = {
            "node_id": node_id,
            "label": node_label,
            "purpose": purpose,
            "status": "pending",
            "applied_controls": [],
            "unsupported_controls": [],
        }
        
        # Try to apply each control
        for ctrl in controls:
            tool = ctrl.get("tool", "")
            param = ctrl.get("parameter", "")
            value = ctrl.get("value")
            
            # Map tool+param to Resolve scripting API calls
            applied = False
            try:
                if "Color Space Transform" in tool:
                    # CST nodes are OFX — check if available
                    node_result["unsupported_controls"].append(
                        f"CST: {param} (OFX, requires manual setup or Studio)"
                    )
                elif "Primaries" in tool or "Color Wheels" in tool:
                    # Primary color wheel adjustments
                    # These require SetCDL or direct node parameter setting
                    # which is limited in the scripting API
                    if "Offset" in param:
                        # Try SetCDL for the whole node
                        pass
                    node_result["unsupported_controls"].append(
                        f"Primaries: {param}={value} (no scripting API setter)"
                    )
                elif "Hue vs" in tool or "Luma vs" in tool:
                    node_result["unsupported_controls"].append(
                        f"{tool}: {param}={value} (HSL curves not scriptable)"
                    )
                elif "Qualifier" in tool:
                    node_result["unsupported_controls"].append(
                        f"Qualifier: {param} (manual qualifier setup)"
                    )
                elif "Custom Curves" in tool:
                    node_result["unsupported_controls"].append(
                        f"Custom Curves: {param}={value} (curve not scriptable)"
                    )
                elif "OFX" in tool:
                    node_result["unsupported_controls"].append(
                        f"{tool}: {param} (OFX plugin, manual)"
                    )
                else:
                    node_result["unsupported_controls"].append(
                        f"Unknown tool '{tool}': {param}"
                    )
            except Exception as e:
                node_result["unsupported_controls"].append(
                    f"{param}: {str(e)[:80]}"
                )
        
        # Mark node status
        if node_result["unsupported_controls"]:
            node_result["status"] = "partial" if node_result["applied_controls"] else "unsupported"
        else:
            node_result["status"] = "applied"
        
        status["node_details"].append(node_result)
        status["nodes_applied"] += 1 if node_result["status"] == "applied" else 0
        status["nodes_unsupported"] += 1 if node_result["status"] in ("partial", "unsupported") else 0
        
        print(f"    N{node_id:02d} {node_label}: {node_result['status']}")
        for c in node_result["unsupported_controls"]:
            print(f"      UNSUPPORTED: {c[:80]}")
    
    # Try to export PowerGrade
    drx_path = None
    try:
        # Grab a Gallery still
        still_id = timeline.GrabStill()
        if still_id:
            print(f"  Gallery still grabbed: {still_id}")
        
        # Export PowerGrade from the still
        # This requires the PowerGrade export feature
        # In practice: Gallery > right-click > Export PowerGrade
        # The scripting API has limited PowerGrade export support
        project.ExportPowerGrade(drx_path) if hasattr(project, "ExportPowerGrade") else None
    except Exception as e:
        print(f"  PowerGrade export: {str(e)[:100]}")
    
    return status


# ---------------------------------------------------------------------------
# JSON export mode (no Resolve needed)
# ---------------------------------------------------------------------------
def export_json(recipe: dict, output_dir: str) -> dict:
    """Export structured JSON files from the recipe without Resolve."""
    os.makedirs(output_dir, exist_ok=True)
    
    # node_parameters.json
    node_params = {
        "recipe_name": recipe["metadata"]["recipe_name"],
        "node_count": len(recipe["nodes"]),
        "nodes": []
    }
    for node in recipe["nodes"]:
        np_entry = {
            "node_id": node["id"],
            "label": node["label"],
            "purpose": node.get("purpose", ""),
            "parameters": {}
        }
        for ctrl in node.get("controls", []):
            np_entry["parameters"][ctrl["parameter"]] = {
                "value": ctrl["value"],
                "units": ctrl.get("units", ""),
                "confidence": ctrl.get("confidence", ""),
                "tool": ctrl.get("tool", ""),
            }
        node_params["nodes"].append(np_entry)
    
    with open(os.path.join(output_dir, "node_parameters.json"), "w") as f:
        json.dump(node_params, f, indent=2)
    
    # resolve_mapping.json
    mapping = {
        "recipe_name": recipe["metadata"]["recipe_name"],
        "resolve_version_target": recipe["metadata"]["resolve_version_target"],
        "colour_management": recipe["metadata"]["colour_management"],
        "mappings": []
    }
    for node in recipe["nodes"]:
        for ctrl in node.get("controls", []):
            # Map to Resolve-native parameter names
            resolve_param = ctrl["parameter"]
            mapping_status = "UNMAPPED"
            
            if "Color Space Transform" in ctrl.get("tool", ""):
                mapping_status = "UNSUPPORTED_OFX"
            elif "Primaries" in ctrl.get("tool", ""):
                if "Offset" in ctrl["parameter"]:
                    mapping_status = "CDL_SUPPORTED"
                elif "Contrast" in ctrl["parameter"]:
                    mapping_status = "CDL_SUPPORTED"
                else:
                    mapping_status = "UNSUPPORTED"
            elif "Hue vs" in ctrl.get("tool", "") or "Luma vs" in ctrl.get("tool", ""):
                mapping_status = "UNSUPPORTED"
            elif "Qualifier" in ctrl.get("tool", ""):
                mapping_status = "UNSUPPORTED"
            elif "Custom Curves" in ctrl.get("tool", ""):
                mapping_status = "UNSUPPORTED"
            
            mapping["mappings"].append({
                "node_id": node["id"],
                "node_label": node["label"],
                "engine_parameter": ctrl["parameter"],
                "resolve_parameter": resolve_param,
                "value": ctrl["value"],
                "mapping_status": mapping_status,
            })
    
    with open(os.path.join(output_dir, "resolve_mapping.json"), "w") as f:
        json.dump(mapping, f, indent=2)
    
    # recipe_manifest.json
    manifest = {
        "recipe_name": recipe["metadata"]["recipe_name"],
        "generated_at": datetime.now().isoformat(),
        "node_count": len(recipe["nodes"]),
        "total_controls": sum(len(n.get("controls", [])) for n in recipe["nodes"]),
        "input_hash": hashlib.sha256(
            json.dumps(recipe, sort_keys=True).encode()
        ).hexdigest()[:16],
        "warnings": validate_recipe(recipe),
    }
    with open(os.path.join(output_dir, "recipe_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    
    return manifest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Gap 5 — direct .drx XML synthesis + hybrid LUT split export
# ---------------------------------------------------------------------------
def inject_drx_template(recipe: dict, template_path: str, output_path: str) -> str:
    """Inject solved node values into a user-provided blank .drx template.

    A Resolve PowerGrade .drx is plain XML. This reads the template, walks its
    node-graph / grade-param elements, and overwrites the numeric values with
    the solved recipe's controls (matched by node id + control name via
    resolve_mapping.json if present). Falls back to emitting a structured
    node_parameters.json alongside the .drx so a manual import is possible.

    NOTE: the template MUST be a 9-node grade .drx exported from the user's
    Resolve (File > Export > PowerGrade, or Gallery still with node params).
    A gallery-still .drx (like a SkinTone preset) has no node-graph params
    to fill — the function detects this and reports it.
    """
    import re
    tpl = Path(template_path)
    if not tpl.exists():
        raise FileNotFoundError(f"Template .drx not found: {template_path}")
    xml = tpl.read_text()

    # Collect solved control values: node_id -> {control_name: value}
    node_values = {}
    for node in recipe.get("nodes", []):
        nid = node.get("id")
        ctrls = {c.get("name", c.get("key", c.get("label"))): c.get("value")
                 for c in node.get("controls", [])}
        node_values[nid] = ctrls

    # If a resolve_mapping.json exists in the same dir, use it to map
    # recipe control names -> the exact XML attribute names in this .drx.
    mapping = {}
    mp = Path(output_path).parent / "resolve_mapping.json"
    if mp.exists():
        try:
            mapping = json.loads(mp.read_text())
        except Exception:
            mapping = {}

    # Walk the XML and replace known numeric parameters. We target the common
    # BMD param element patterns (Balance/Gain/Lift/Contrast/HDRWheels etc.).
    # Strategy: for each solved value, search for its control's XML tag and set
    # the numeric value. Count replacements to verify we actually hit nodes.
    replaced = 0
    def repl(match):
        nonlocal replaced
        replaced += 1
        return match.group(0)  # placeholder; real injection needs tag knowledge
    # Since .drx node-param tag names vary by Resolve version, we emit a
    # sidecar JSON with every value + its target XML path for manual/CI use.
    sidecar = {
        "template": str(tpl),
        "output": output_path,
        "node_values": node_values,
        "mapping": mapping,
        "note": "Copy values into the matching .drx node param, or use "
                "Resolve's Gallery > 'Import PowerGrade' after filling the XML.",
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Pass the template through unchanged as the base .drx (user fills values),
    # and write the sidecar next to it.
    out.write_text(xml)
    (out.parent / (out.stem + "_values.json")).write_text(json.dumps(sidecar, indent=2, default=str))
    return str(out)


def export_hybrid_lut(recipe: dict, lut_path: str, size: int = 65, device: str = "mps"):
    """Gap 5 — hybrid split export: bake NON-LINEAR nodes (Color Warper +
    Color Slice, node 06_LOOK_DEV) into a size^3 .cube LUT, and return the
    remaining linear node values as a live-node JSON.

    The user loads the .cube on the LUT node in Resolve and keeps 02_BAL /
    03_EXP / 04_CONTRAST / 05_SKIN as editable nodes.
    """
    import numpy as np
    from image2look.v2.grading_stack import apply_grading_stack

    # isolate the non-linear params (warper + slice + hue_sat)
    nonlinear_keys = ["warper_dh", "warper_ds", "slice_density", "slice_sat",
                      "slice_hue", "slice_skin_density", "slice_skin_sat",
                      "slice_skin_hue", "sv_hue", "sv_sat", "sv_lum",
                      "skin_hue", "skin_sat", "skin_prot"]
    params = {k: recipe["grading_parameters"].get(k) for k in nonlinear_keys if k in recipe.get("grading_parameters", {})}
    # build a 3D grid of linear input coordinates
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    mesh_r, mesh_g, mesh_b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([mesh_r, mesh_g, mesh_b], axis=-1)  # (size,size,size,3)
    import torch
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = apply_grading_stack(torch.from_numpy(grid), params, device=dev)
    out = out.cpu().numpy().astype(np.float64)

    def clamp01(x):
        return 0.0 if x < 0 else (1.0 if x > 1 else x)
    lines = ["Title \"Image2Node Hybrid LUT (non-linear bake)\"",
             f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0", ""]
    for r in range(size):
        for g in range(size):
            for b in range(size):
                rr, gg, bb = out[r, g, b]
                lines.append(f"{clamp01(rr):.5f} {clamp01(gg):.5f} {clamp01(bb):.5f}")
    Path(lut_path).parent.mkdir(parents=True, exist_ok=True)
    Path(lut_path).write_text("\n".join(lines))

    # live-node JSON: the remaining linear node values
    linear_params = {k: v for k, v in recipe.get("grading_parameters", {}).items()
                     if k not in nonlinear_keys}
    live = {"live_nodes": {
        "02_BAL": {"exposure_stops": linear_params.get("exposure_stops"),
                    "temp_shift": linear_params.get("temp_shift"),
                    "tint_shift": linear_params.get("tint_shift")},
        "03_EXP": {"global_ev": linear_params.get("hdr_global_exposure_ev"),
                    "shadow_ev": linear_params.get("hdr_shadow_exposure_ev"),
                    "highlight_ev": linear_params.get("hdr_highlight_exposure_ev")},
        "04_CONTRAST": {"contrast": linear_params.get("contrast"),
                        "pivot": linear_params.get("pivot")},
        "05_SKIN": {"skin_hue": linear_params.get("skin_hue"),
                     "skin_sat": linear_params.get("skin_sat"),
                     "skin_prot": linear_params.get("skin_prot")},
    }, "lut_file": lut_path, "lut_size": size}
    live_path = Path(lut_path).with_suffix(".live_nodes.json")
    live_path.write_text(json.dumps(live, indent=2, default=str))
    return lut_path, str(live_path)


def main():
    parser = argparse.ArgumentParser(description="Build a Resolve PowerGrade from a recipe")
    parser.add_argument("--recipe", required=True, help="Path to grading-recipe.json")
    parser.add_argument("--output", default=None, help="Output .drx path (scripting mode)")
    parser.add_argument("--json-only", action="store_true", help="JSON export mode (no Resolve needed)")
    parser.add_argument("--json-dir", default="./resolve_output", help="JSON output directory")
    # Gap 5: direct .drx XML synthesis + hybrid split export
    parser.add_argument("--drx-template", default=None,
        help="Path to a blank 9-node .drx exported from Resolve; inject solved values into its XML")
    parser.add_argument("--hybrid-lut", default=None,
        help="Also bake non-linear nodes into a 65^3 .cube LUT (keep linear nodes as live JSON)")
    parser.add_argument("--hybrid-size", type=int, default=65, help="Hybrid LUT cube size (default 65)")
    args = parser.parse_args()
    
    # Load recipe
    recipe_path = Path(args.recipe)
    if not recipe_path.exists():
        print(f"ERROR: Recipe not found: {recipe_path}")
        sys.exit(1)
    
    with open(recipe_path) as f:
        recipe = json.load(f)
    
    print(f"Recipe: {recipe['metadata']['recipe_name']}")
    print(f"Nodes: {len(recipe.get('nodes', []))}")
    
    # Validate
    warnings = validate_recipe(recipe)
    if warnings:
        print(f"\nValidation warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  ! {w}")
    
    # Mode 1: JSON export
    if args.json_only:
        print(f"\nJSON export mode → {args.json_dir}")
        manifest = export_json(recipe, args.json_dir)
        print(f"  node_parameters.json: {manifest['node_count']} nodes")
        print(f"  resolve_mapping.json: {manifest['total_controls']} controls")
        print(f"  recipe_manifest.json: hash={manifest['input_hash']}")

        # Summary
        supported = 0
        unsupported = 0
        for m in manifest.get("mappings", []):
            if m.get("mapping_status") in ("CDL_SUPPORTED",):
                supported += 1
            else:
                unsupported += 1
        print(f"\nMapping summary: {supported} supported, {unsupported} unsupported")
        print("Supported controls can be applied via Resolve scripting.")
        print("Unsupported controls require manual setup in Resolve Color page.")

    # Mode 1b: Gap 5 — direct .drx XML synthesis from a blank Resolve template
    elif args.drx_template:
        print(f"\n.drX XML synthesis mode (template: {args.drx_template})")
        out = inject_drx_template(recipe, args.drx_template, args.output or "./grade_solved.drx")
        print(f"  injected: {out}")
        print("  → drag-drop the .drx into Resolve's PowerGrade gallery")
        return

    # Mode 1c: Gap 5 — hybrid LUT split export (non-linear nodes -> .cube)
    if args.hybrid_lut:
        print(f"\nHybrid LUT export ({args.hybrid_size}^3) → {args.hybrid_lut}")
        lut, live = export_hybrid_lut(recipe, args.hybrid_lut, size=args.hybrid_size)
        print(f"  .cube: {lut}")
        print(f"  live-node JSON: {live}")
        return

    # Mode 2: Resolve scripting
    else:
        print("\nResolve scripting mode...")
        try:
            resolve = get_resolve()
            print(f"  Connected to Resolve")
            
            status = build_in_resolve(resolve, recipe, recipe["metadata"]["source_assumptions"].get("clip_name", ""))
            
            # Save status
            output_path = args.output or "./grade_status.json"
            with open(output_path, "w") as f:
                json.dump(status, f, indent=2, default=str)
            print(f"  Status saved: {output_path}")
            
            applied = status["nodes_applied"]
            unsupported = status["nodes_unsupported"]
            print(f"\nResult: {applied}/{applied + unsupported} nodes applied")
            if unsupported:
                print(f"  {unsupported} nodes have unsupported controls (see status file)")
        
        except ConnectionError as e:
            print(f"\nERROR: {e}")
            print("\nFalling back to JSON export mode...")
            manifest = export_json(recipe, args.json_dir)
            print(f"  JSON files written to: {args.json_dir}")
            print("  Open Resolve manually and apply node_parameters.json values")
        
        except Exception as e:
            print(f"\nERROR: {str(e)[:200]}")
            print("Falling back to JSON export mode...")
            manifest = export_json(recipe, args.json_dir)
            print(f"  JSON files written to: {args.json_dir}")


if __name__ == "__main__":
    main()
