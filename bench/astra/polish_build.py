"""Strip unused definitions from a frozen codec while retaining its source comments.

Run after setting the parent variant's wire format and PQ switches. Example:
    python -B bench/astra/polish_build.py asp_expand asp_tidy

The builder never imports or evaluates a submission. It edits source lines,
then checks the parsed result against each intended AST transformation.
"""

import argparse
import ast
import builtins
import hashlib
import io
import keyword
import symtable
import tokenize

from build import SUB
from field_build import code_only


ENTRY = {"__init__", "compress", "decompress", "observe_prefill"}
LAYOUT = {
    "self.old_wire": {"old_wire": False},
    "not (self.batch_pq and self.batch_restore)": {"batch_pq": True, "batch_restore": True},
    "not (self.batch_pq and self.batch_encode)": {"batch_pq": True, "batch_encode": True},
}


def _class(tree):
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVCompressor"]
    return cls


def _check(expected, text):
    actual = ast.parse(text)
    if ast.dump(expected) != ast.dump(actual):
        raise ValueError("Source edit did not preserve the intended syntax tree")
    return text


def _edit(lines, edits):
    for first, last, replacement in sorted(edits, reverse=True):
        lines[first - 1:last] = replacement
    return "".join(lines)


def _specialize(raw):
    """Fold three false layout tests only, never data or packet decisions."""
    tree = ast.parse(raw)
    cls = _class(tree)
    values = {}
    for item in cls.body:
        if isinstance(item, ast.Assign) and len(item.targets) == 1:
            key = item.targets[0]
            if isinstance(key, ast.Name) and isinstance(item.value, ast.Constant):
                values[key.id] = item.value.value
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            values.pop(node.attr, None)
    lines = raw.splitlines(keepends=True)
    edits = []
    for method in cls.body:
        if not isinstance(method, ast.FunctionDef) or method.name not in {
            "compress", "bridge_compress", "expand_rows", "pack"
        }:
            continue
        retained = []
        for stmt in method.body:
            required = LAYOUT.get(ast.unparse(stmt.test)) if isinstance(stmt, ast.If) else None
            if not required or any(values.get(k) is not v for k, v in required.items()):
                retained.append(stmt)
                continue
            replacement = []
            if stmt.orelse:
                # Keep the fast wire implementation and its comments verbatim.
                marker = next(i for i in range(stmt.lineno, stmt.end_lineno)
                              if lines[i].strip() == "else:" and lines[i].startswith(" " * stmt.col_offset + "else:"))
                replacement = [line[4:] if line.strip() else line for line in lines[marker + 1:stmt.end_lineno]]
            edits.append((stmt.lineno, stmt.end_lineno, replacement))
            retained.extend(stmt.orelse)
        method.body = retained
    return _check(tree, _edit(lines, edits))


def _safe_definition(fn):
    """Unknown decorators, defaults and annotations may have import-time effects."""
    args = fn.args
    if any(ast.unparse(d) != "torch.inference_mode()" for d in fn.decorator_list):
        return False
    if fn.returns or any(isinstance(n, ast.arg) and n.annotation for n in ast.walk(args)):
        return False
    return all(isinstance(n, ast.Constant) or n is None for n in args.defaults + args.kw_defaults)


def _globals(scope):
    # Include callbacks, comprehensions and other nested functions. In
    # particular a local function named fit need not keep a global namesake.
    names = {s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced()}
    for child in scope.get_children():
        names.update(_globals(child))
    return names


def _unresolved(text):
    root = symtable.symtable(text, "compress.py", "exec")
    defined = {s.get_name() for s in root.get_symbols() if s.is_assigned() or s.is_imported()}
    return _globals(root) - defined - set(dir(builtins)) - {"__file__", "__name__"}


def _first(lines, node):
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    while first > 1 and lines[first - 2].startswith(" " * node.col_offset + "#"):
        first -= 1
    return first


def _prune(raw):
    """Walk dependencies from both public phases, retaining ambiguous edges."""
    tree = ast.parse(raw)
    cls = _class(tree)
    root = symtable.symtable(raw, "compress.py", "exec")
    methods, = [s for s in root.get_children() if s.get_name() == cls.name]
    definitions, symbols, keep = {}, {}, set()
    pending = []
    for owner, scope, kind in ((tree, root, "global"), (cls, methods, "method")):
        tables = {(s.get_name(), s.get_lineno()): s for s in scope.get_children()}
        for node in owner.body:
            if node is cls:
                pending.extend((item, None) for item in [*node.bases, *node.keywords, *node.decorator_list])
            elif isinstance(node, ast.FunctionDef):
                key = kind, node.name
                if key in definitions:
                    raise ValueError(f"Duplicate definition {node.name}")
                definitions[key] = node
                table = tables.get((node.name, node.lineno))
                symbols[key] = _globals(table) if table is not None else None
                if node.name in ENTRY or node.name.startswith("__") or not _safe_definition(node):
                    keep.add(key)
                    # Defaults and decorators are evaluated in the outer scope.
                    symbols[key] = None
            else:
                # Keep imports, constants and auxiliary classes such as the
                # probe cache, whose methods can be called by transformers.
                pending.append((node, None))
    pending.extend((definitions[key], symbols[key]) for key in keep)
    while pending:
        node, globals_used = pending.pop()
        for part in ast.walk(node):
            if isinstance(part, ast.Attribute):
                # Keep matching methods even if the receiver is an alias.
                key = "method", part.attr
            elif isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
                if globals_used is not None and part.id not in globals_used:
                    continue
                key = "global", part.id
            else:
                continue
            if key in definitions and key not in keep:
                keep.add(key)
                pending.append((definitions[key], symbols[key]))
    lines = raw.splitlines(keepends=True)
    unused = {node for key, node in definitions.items() if key not in keep}
    edits = [(_first(lines, node), node.end_lineno, []) for node in unused]
    tree.body = [n for n in tree.body if n not in unused]
    cls.body = [n for n in cls.body if n not in unused]
    return _check(tree, _edit(lines, edits))


_BINARY = {
    "+", "-", "*", "/", "//", "%", "@", "=", "+=", "-=", "*=", "/=",
    "==", "!=", "<", "<=", ">", ">=", "<<", ">>", "&", "^", "|",
}

_COMMENTS = {
    "# The default True retains the reference fitting order.":
        "# True fits the transfer after the latent update.",
    "# Reuse finalize's output instead of rebuilding it from the packet.":
        "# Reuse the current reconstruction for the offset correction.",
    "# In development, fast=True can pass this logical payload directly":
        "# The encoder can verify a logical payload before entropy coding.",
    "# to decompress() without paying the wire coding cost.": "",
    "# The answer must terminate in this many steps, including EOS.":
        "# The sparse branch checks every step through EOS within this limit.",
}


def _format(raw):
    """Space compact generated expressions without unparsing comments or literals."""
    tree = ast.parse(raw)
    lines = raw.splitlines()
    spaces = {}
    protected = set()
    prev, depth = None, 0
    for t in tokenize.generate_tokens(io.StringIO(raw).readline):
        row, col = t.start
        if row != t.end[0]:
            protected.update(range(row, t.end[0] + 1))
        if t.type == tokenize.OP:
            if t.string == ",":
                after = t.end[1]
                if lines[row - 1][after:after + 1] not in ")]}":
                    spaces.setdefault(row, set()).add(after)
            elif t.string in _BINARY and (t.string != "=" or not depth):
                # Starred arguments, unary signs and decorators stay tight.
                left = prev is not None and prev.end[0] == row and (
                    prev.type in (tokenize.NUMBER, tokenize.STRING) or
                    prev.string in (")", "]", "}") or
                    (prev.type == tokenize.NAME and not keyword.iskeyword(prev.string))
                )
                if left:
                    spaces.setdefault(row, set()).update((col, t.end[1]))
            depth += int(t.string in "([{") - int(t.string in ")]}")
        prev = t

    before = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            before[_first(lines, node)] = 2
        if isinstance(node, ast.ClassDef):
            for method in node.body[1:]:
                if isinstance(method, ast.FunctionDef):
                    before[_first(lines, method)] = 1
    for parent in ast.walk(tree):
        if not isinstance(parent, ast.FunctionDef):
            continue
        for i, child in enumerate(parent.body):
            if not isinstance(child, ast.FunctionDef):
                continue
            if i:
                before[_first(lines, child)] = 1
            if i + 1 < len(parent.body):
                before[child.end_lineno + 1] = 1
    out = []
    blank = 0
    for row, line in enumerate(lines, 1):
        if row in protected:
            out.extend([""] * blank)
            out.append(line)
            blank = 0
            continue
        if not line.strip():
            blank = 1
            continue
        if line.strip() in _COMMENTS:
            comment = _COMMENTS[line.strip()]
            if not comment:
                continue
            line = " " * (len(line) - len(line.lstrip())) + comment
        for col in sorted(spaces.get(row, ()), reverse=True):
            if 0 < col < len(line) and not line[col - 1].isspace() and not line[col].isspace():
                line = line[:col] + " " + line[col:]
        if out:
            out.extend([""] * before.get(row, blank))
        out.append(line.rstrip())
        blank = 0
    return _check(tree, "\n".join(out) + "\n")


def polish(raw):
    """Return a standalone submission with the parent's frozen layout and assets."""
    tree = ast.parse(raw)
    missing = _unresolved(raw)
    names = {node.name for node in _class(tree).body if isinstance(node, ast.FunctionDef)}
    if not {"__init__", "compress", "decompress"} <= names:
        raise ValueError("Missing KVCompressor entry point")
    # A future template using reflection could name a function in a string.
    # In that case preserve every definition and only adjust whitespace.
    dynamic = {"eval", "exec", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
    if not any((isinstance(n, ast.Name) and n.id in dynamic) or
               (isinstance(n, ast.Attribute) and n.attr == "__dict__") for n in ast.walk(tree)):
        raw = _prune(_specialize(raw))
    result = _format(raw)
    compile(result, "compress.py", "exec")
    lost = _unresolved(result) - missing
    if lost:
        raise ValueError(f"Removed required global definitions: {sorted(lost)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", nargs="?", default="asp_expand")
    parser.add_argument("target", nargs="?", default="asp_tidy")
    args = parser.parse_args()
    if not (args.parent.isidentifier() and args.target.isidentifier()
            and args.target.startswith("asp_") and args.parent != args.target):
        parser.error("Use distinct submission names and an asp_ target")
    raw = (SUB / args.parent / "compress.py").read_text(encoding="utf-8")
    code = polish(raw)
    if len(code.encode()) > 2**20 or (SUB / args.parent / "assets.pt").stat().st_size > 100 * 2**20:
        parser.error("Submission exceeds the file size limits")
    code_only(args.target, code, args.parent)
    print(args.target, len(raw.encode()), "->", len(code.encode()), hashlib.sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    main()
