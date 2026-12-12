"""Turns the official SMPL model file into a chumpy-free pickle that TransPose's
``articulate.ParametricModel`` can load on any Python / NumPy version.

    python -m rmi.smpl_tools --src /workspace/smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl \
                             --dst /workspace/rmi_work/models/SMPL_male_clean.pkl

The official file ("SMPL for Python" v1.0.0, male, 10 shape PCs, from https://smpl.is.tue.mpg.de)
stores some arrays as chumpy objects. They are read with chumpy when it can be imported, otherwise
with a small stand-in class, and written back as plain NumPy arrays.
"""

import argparse
import os
import pickle

import numpy as np

from .compat import apply_compat_shims

REQUIRED = ('J_regressor', 'weights', 'posedirs', 'shapedirs', 'v_template', 'f', 'kintree_table')


class _ChumpyStub(object):
    """Stands in for chumpy classes while unpickling when chumpy cannot be imported."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        items = state if isinstance(state, tuple) else (state,)
        for item in items:
            if isinstance(item, dict):
                self.__dict__.update(item)


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'chumpy' or module.startswith('chumpy.'):
            return _ChumpyStub
        return super().find_class(module, name)


def _to_numpy(value):
    if isinstance(value, _ChumpyStub):
        inner = value.__dict__.get('x')
        if inner is None:       # fall back to the largest array stored in the object
            arrays = [v for v in value.__dict__.values() if isinstance(v, np.ndarray)]
            if not arrays:
                raise ValueError('found a chumpy object that cannot be read without chumpy; '
                                 'install chumpy (pip install chumpy) and run again')
            inner = max(arrays, key=lambda a: a.size)
        return _to_numpy(inner)
    if type(value).__module__.split('.')[0] == 'chumpy':
        return np.array(value)
    return value


def load_official(path):
    """Returns (dict, description of the loader that worked)."""
    if path.lower().endswith('.npz'):
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}, 'npz'
    apply_compat_shims()
    try:
        with open(path, 'rb') as f:
            return pickle.load(f, encoding='latin1'), 'pickle'
    except Exception as first:      # usually: chumpy missing or not importable
        try:
            with open(path, 'rb') as f:
                return _StubUnpickler(f, encoding='latin1').load(), 'pickle without chumpy'
        except Exception as second:
            raise RuntimeError('could not read the SMPL model %s\n  normal load: %r\n  fallback load: %r'
                               % (path, first, second))


def make_clean(src, dst):
    import scipy.sparse as sp

    if not os.path.isfile(src):
        raise FileNotFoundError(
            'SMPL model file not found: %s\n'
            'Download "SMPL for Python" version 1.0.0 from https://smpl.is.tue.mpg.de (free registration), unzip it '
            'and copy smpl/models/basicmodel_m_lbs_10_207_0_v1.0.0.pkl to that location (or set SMPL_FILE).' % src)
    data, how = load_official(src)
    if not isinstance(data, dict):
        raise ValueError('%s does not contain a model dictionary' % src)
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise KeyError('%s is missing %s - is this the official SMPL model?' % (src, missing))

    regressor = data['J_regressor']
    regressor = regressor.toarray() if sp.issparse(regressor) else _to_numpy(regressor)
    regressor = np.asarray(regressor, dtype=np.float64)
    out = {'J_regressor': sp.csc_matrix(regressor)}
    for key in ('weights', 'posedirs', 'shapedirs', 'v_template'):
        out[key] = np.asarray(_to_numpy(data[key]), dtype=np.float64)
    if 'J' in data:
        out['J'] = np.asarray(_to_numpy(data['J']), dtype=np.float64)
    else:
        out['J'] = regressor.dot(out['v_template'])
    out['f'] = np.asarray(_to_numpy(data['f']))
    out['kintree_table'] = np.asarray(_to_numpy(data['kintree_table']))

    expected = {'v_template': (6890, 3), 'weights': (6890, 24), 'J': (24, 3)}
    for key, shape in expected.items():
        if tuple(out[key].shape) != shape:
            raise ValueError('%s: "%s" has shape %s, expected %s. TransPose needs the 24-joint SMPL body model '
                             '(not SMPL-H / SMPL-X).' % (src, key, tuple(out[key].shape), shape))
    if regressor.shape != (24, 6890):
        raise ValueError('%s: J_regressor has shape %s, expected (24, 6890)' % (src, regressor.shape))
    if out['shapedirs'].ndim != 3 or out['shapedirs'].shape[2] < 10:
        raise ValueError('%s: unexpected shapedirs shape %s' % (src, out['shapedirs'].shape))
    out['shapedirs'] = np.ascontiguousarray(out['shapedirs'][:, :, :10])    # TransPose uses 10 shape parameters

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(out, f, protocol=2)
    os.replace(tmp, dst)
    return how


def main():
    parser = argparse.ArgumentParser(description='Write a chumpy-free copy of the official SMPL model.')
    parser.add_argument('--src', required=True)
    parser.add_argument('--dst', required=True)
    args = parser.parse_args()
    how = make_clean(args.src, args.dst)
    print('SMPL model read (%s) and written to %s' % (how, args.dst))


if __name__ == '__main__':
    main()
