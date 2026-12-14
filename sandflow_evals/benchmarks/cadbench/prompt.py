"""CADBench eval_vlm defaults from the frozen upstream checkout."""

import re

from .sample import CODE_REV as REVISION

SYSTEM = 'You are an expert CAD engineer and 3D modeling specialist with deep knowledge of mechanical design, geometric modeling, and CadQuery.'
USER = """Generate CadQuery Python code to create this 3D CAD model
based on the provided image.

Requirements:
- Use CadQuery syntax
- Create a variable called 'result' containing the final geometry
- Include all necessary imports
- Use parametric dimensions where appropriate
- The code must be executable and create valid solid geometry
- The last line must be: result = <your_final_geometry>
- Do NOT include show_object, exportStep, or any display/export calls
- ALWAYS use method chaining for Workplane operations -- never call methods like moveTo, lineTo, close, extrude, box, circle etc. without capturing the return value. Every Workplane method returns a new object; chain them or reassign, like:
  result = (cq.Workplane()
      .moveTo(0, 0)
      .lineTo(10, 0)
      .close()
      .extrude(5))

Return ONLY the Python code, no explanations."""


def extract_code(response):
    # Same precedence as APIInferenceEngine.extract_code at the frozen CADBench revision.
    for fence in ("python", r"\w+", ""):
        match = re.search(rf"```{fence}\s*\n(.*?)```", response, re.DOTALL)
        if match:
            return match.group(1).strip()
    return response
