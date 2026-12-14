"""Classify upstream namespace failures before replaying a program."""
import re
import symtable

NAME = re.compile(r"\bname '([^']+)' is not defined")
UNBOUND = re.compile(r"\b(?:cannot access (?:local|free) variable|local variable .* referenced before assignment)")
CAD = re.compile(
    r"\b(?:cadquery|OCP|OCC|Workplane|Sketch|\w*Selector|Vector|BRep\w*|\w+::\w+|"
    r"StdFail\w*|Compound|TopAbs|TopExp|Plane\.__init__|Shape\.(?:scale|__init__)|"
    r"centerOption|FontName|projectToPlane)\b"
    r"|\b(?:fillet|chamfer|wire|solid|loft|planar|co-planar|extrude|revolv|sweep|edge|face|"
    r"arc|profile|intersect|boolean|vertices|shell|tangent|entities|3-tuple)\w*\b"
    r"|Can not return the Nth element|No start point specified|Cannot union type"
    r"|Expected \{\{'XY'|Supported names are \['XY'",
    re.IGNORECASE,
)


def nested_scopes(scope):
    for child in scope.get_children():
        yield child
        yield from nested_scopes(child)


def classify(receipt, program, variable):
    """Use the first archived failure and inspect only lexical name bindings."""
    if receipt["exec"]:
        return "success" if receipt["vsr_30"] else ("timeout" if receipt["status"] == 1 else "scoring")
    error = receipt["details"] or ""
    if receipt["status"] == 2 or "timeout" in error.lower():
        return "timeout"
    try:
        body = symtable.symtable(program, "program.py", "exec")
    except SyntaxError:
        return "syntax"
    missing = NAME.search(error)
    if missing:
        name = missing[1]
        symbol = body.lookup(name) if name in body.get_identifiers() else None
        bound = symbol and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace())
        nested = any(name in child.get_identifiers() and child.lookup(name).is_global()
                     and child.lookup(name).is_referenced() for child in nested_scopes(body))
        if (bound and (nested or re.search(r"\b(?:globals|eval|exec)\s*\(", program))
                and not symbol.is_declared_global()):
            return "scope"
        if name == variable and not bound:
            return "output_name"
        return "other_name"
    if UNBOUND.search(error):
        return "other_name"
    return "cad" if CAD.search(error) else "other"
