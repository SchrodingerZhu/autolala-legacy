#!/usr/bin/env python3
"""Verify (or print) the `simulation.dims` attribute of an affine MLIR kernel.

cachegrind-runner declares one C array per `ARRAY_<k>` id, where raffine
assigns k in the order in which memrefs are *first accessed* by an
affine.load/affine.store in the target function — not the argument order.
This script derives that order from the text of the file, together with the
static memref shapes of the function arguments, and compares it with the
attribute the file carries.

    check-dims.py FILE.mlir ...      # exit 1 and explain on any mismatch
    check-dims.py --print FILE.mlir  # print the expected attribute value
    check-dims.py --fix FILE.mlir    # rewrite the attribute in place

Static shapes must be covered by the attribute (a larger declaration is
fine, see below); arguments with dynamic shapes (memref<?x?xf64>) cannot be
sized from the text, so for them only rank and first-access order are checked.
"""
import re
import sys

ARG_RE = re.compile(r"%(\w+)\s*:\s*memref<([^>]*)>")
ACCESS_RE = re.compile(r"affine\.(?:load|store)\b[^\n]*?%(\w+)\[")
DIMS_RE = re.compile(r'"simulation\.dims"\s*=\s*"([^"]*)"')


def expected_shapes(text):
    """[(arg name, [dim or '?', ...])] in first-access order."""
    header = text[: text.index("{", text.index("func.func"))]
    shapes = {name: shape.split("x")[:-1] for name, shape in ARG_RE.findall(header)}
    order = []
    for name in ACCESS_RE.findall(text):
        if name in shapes and name not in order:
            order.append(name)
    return [(name, shapes[name]) for name in order]


def parse_attr(text):
    m = DIMS_RE.search(text)
    if not m:
        return None
    out = []
    for entry in re.sub(r"\s+", "", m.group(1)).split(";"):
        if entry:
            name, dims = entry.split(":")
            out.append((name, dims.split("x")))
    return out


def reconcile(path, text):
    """Return (want_entries, problems) — the attribute the file should carry."""
    expected = expected_shapes(text)
    have = parse_attr(text) or []
    want, problems = [], []
    for k, (arg, dims) in enumerate(expected):
        key = f"ARRAY_{k}"
        old = dict(have).get(key)
        if all(d.isdigit() for d in dims):
            # The analyzer never reads memref shapes (its curve is identical
            # for memref<50x40x60> and memref<64x64x64>); the attribute only
            # has to cover the accessed index range, which the memref type
            # sometimes understates (covariance's memref<62560> is indexed up
            # to 65535, doitgen's memref<50x40x60> is looped to 64). A larger
            # declaration is accepted; the simulators pad rows to whole lines
            # (--row-align), so the extra extent never changes block identity.
            # An access past the declaration is caught at run time (the
            # cachegrind build faults, the trace generator traps).
            if old is None or len(old) != len(dims) or not all(x.isdigit() for x in old) \
                    or any(int(x) < int(d) for x, d in zip(old, dims)):
                problems.append(f"{key} (%{arg}): have {old and 'x'.join(old)}, need at least {'x'.join(dims)}")
                want.append((key, dims))
            else:
                want.append((key, old))
        else:  # dynamic: keep the declared sizes, check rank and order
            if old is None or len(old) != len(dims):
                problems.append(f"{key} (%{arg}): rank {len(dims)} but attribute has {old and 'x'.join(old)}")
                want.append((key, [d if d.isdigit() else "?" for d in dims]))
            else:
                want.append((key, old))
    if len(have) != len(expected):
        problems.append(f"attribute lists {len(have)} arrays, {len(expected)} are accessed")
    return want, problems


def render(entries):
    return ";".join(f"{k}:{'x'.join(d)}" for k, d in entries)


def main(argv):
    show, fix = "--print" in argv, "--fix" in argv
    files = [a for a in argv if not a.startswith("--")]
    bad = 0
    for path in files:
        text = open(path).read()
        want, problems = reconcile(path, text)
        if show:
            print(f'{path}: "simulation.dims" = "{render(want)}"')
            continue
        if not problems:
            print(f"{path}: ok ({len(want)} arrays)")
            continue
        if fix and "?" not in render(want):
            new = DIMS_RE.sub(lambda m: f'"simulation.dims" = "{render(want)}"', text, count=1)
            open(path, "w").write(new)
            print(f"{path}: fixed -> {render(want)}")
            continue
        print(f"{path}: MISMATCH")
        for pr in problems:
            print(f"  {pr}")
        bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
