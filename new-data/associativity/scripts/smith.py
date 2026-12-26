"""Smith's set-associativity transformation evaluated at chosen capacities.

Same formula as `denning::MissRatioCurve::compute_assoc` (assoc-conv): under a
uniform set mapping, a reuse whose LRU stack distance is r hits an a-way cache
of S sets with probability P[Binom(r, 1/S) <= a-1] = I_{1-1/S}(r-a+1, a),
the regularized incomplete beta; reuses with r <= a-1 always hit. Where
assoc-conv evaluates every capacity from a lines to the footprint (O(n^2) in
the number of turning points), this evaluates only the capacities asked for.
"""
import json
import numpy as np
from scipy.special import betainc


def load_curve(path):
    d = json.load(open(path))
    c = d["miss_ratio_curve"]
    return np.asarray(c["turning_points"], float), np.asarray(c["miss_ratio"], float), int(str(d["total_count"]).split()[0])


def rd_portions(miss_ratio):
    """q_j: portion of accesses whose reuse distance equals turning point j."""
    hit = 1.0 - miss_ratio
    q = np.empty_like(hit)
    q[0] = hit[0]
    q[1:] = hit[1:] - hit[:-1]
    return q


def assoc_miss_ratio(turning_points, miss_ratio, assoc, sets):
    """Miss ratio of an `assoc`-way cache with `sets` sets (capacity assoc*sets lines)."""
    a = float(assoc)
    if sets == 1:  # a single a-way set is an a-line fully associative cache
        idx = np.searchsorted(turning_points, a, side="right") - 1
        return float(miss_ratio[max(idx, 0)])
    r = turning_points
    q = rd_portions(miss_ratio)
    mask = r > a - 1.0
    hit = betainc(r[mask] - a + 1.0, a, 1.0 - 1.0 / sets)
    return float(np.sum(q[mask] * (1.0 - hit)))


if __name__ == "__main__":
    import sys
    tp, mr, total = load_curve(sys.argv[1])
    a = int(sys.argv[2])
    for s in map(int, sys.argv[3:]):
        print(s, assoc_miss_ratio(tp, mr, a, s))
