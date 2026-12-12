"""Compatibility shims for the old dependencies of TransPose.

The official SMPL pickle contains chumpy objects, and chumpy still uses names that newer Python and
NumPy versions removed (inspect.getargspec, numpy.bool / int / float / ...). Restoring those names
lets chumpy import on a current RunPod image; nothing else is changed.
"""

import inspect
import warnings

import numpy as np


def apply_compat_shims():
    if not hasattr(inspect, 'getargspec'):
        inspect.getargspec = inspect.getfullargspec
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, value in (('bool', bool), ('int', int), ('float', float), ('complex', complex),
                            ('object', object), ('str', str), ('unicode', str)):
            if not hasattr(np, name):
                setattr(np, name, value)
