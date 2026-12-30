# cython: language_level=3
"""Hand-written checks for parameters PCL takes on trust.

`x <= 0` lets NaN through, and infinity passes any lower bound; both end
as a grid of 0 or 2^63 cells, an assertion in a kd-tree, or a loop that
never ends.
"""

from libc.math cimport isfinite


cdef inline int positive(double value, str name) except -1:
    if not (value > 0 and isfinite(value)):
        raise ValueError("%s must be positive and finite, got %r"
                         % (name, value))
    return 0


cdef inline int finite(double value, str name) except -1:
    if not isfinite(value):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return 0
