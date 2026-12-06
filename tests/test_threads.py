"""Pin already-loaded BLAS pools across NumPy wheel naming conventions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from participants import pretrained_policy


class ThreadLimitTests(unittest.TestCase):
    def test_numpy_one_two_and_mkl_library_symbols(self):
        names = {'libopenblas64_p-r0-test.so': 'openblas_set_num_threads64_',
                 'libscipy_openblas64_test.so': 'scipy_openblas_set_num_threads64_',
                 'libmkl_rt.so': 'MKL_Set_Num_Threads'}
        functions = {name: Mock() for name in names}
        with TemporaryDirectory() as directory:
            root = Path(directory); (root / 'numpy.libs').mkdir()
            for name in names:
                (root / 'numpy.libs' / name).touch()
            def library(path, **kwargs):
                name = Path(path).name
                return SimpleNamespace(**{names[name]: functions[name]})
            with patch.object(pretrained_policy.np, '__file__', str(root / 'numpy' / '__init__.py')), \
                 patch.object(pretrained_policy.os, 'RTLD_NOLOAD', 4, create=True), \
                 patch.object(Path, 'is_file', return_value=False), \
                 patch.object(pretrained_policy.ctypes, 'CDLL', side_effect=library):
                result = pretrained_policy._limit_blas_threads()
            self.assertEqual(len(result), 3)
            for function in functions.values():
                function.assert_called_once_with(1)

    def test_unavailable_backend_does_not_claim_success(self):
        with patch.object(pretrained_policy.os, 'RTLD_NOLOAD', None, create=True):
            self.assertEqual(pretrained_policy._limit_blas_threads(), [])
