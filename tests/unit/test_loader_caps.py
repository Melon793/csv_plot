"""能力谓词 `is_lazy_loader` 与 `is_grouped_loader` 正交分离单元测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.core.config import is_grouped_loader, is_lazy_loader as config_is_lazy_loader
from src.data.base_loader import BaseDataLoader
from src.data.blf_loader import BLFLazyLoader
from src.data.excel_loader import ExcelDataLoader
from src.data.loader import FastDataLoader
from src.data.loader_caps import is_lazy_loader
from src.data.mdf_lazy_loader import MDFLazyLoader


class TestIsLazyLoader:
    def test_none_and_unannotated_doubles_are_false(self):
        assert is_lazy_loader(None) is False
        assert is_lazy_loader(object()) is False

        class _LegacyDouble:
            LOADER_TYPE = "csv"

        assert is_lazy_loader(_LegacyDouble()) is False

    def test_memory_loaders_mark_is_lazy_false(self):
        assert BaseDataLoader.IS_LAZY is False
        assert FastDataLoader.IS_LAZY is False
        assert ExcelDataLoader.IS_LAZY is False

        assert is_lazy_loader(BaseDataLoader()) is False
        assert is_lazy_loader(object.__new__(FastDataLoader)) is False
        assert is_lazy_loader(object.__new__(ExcelDataLoader)) is False

    def test_existing_lazy_loaders_mark_is_lazy_true(self):
        assert MDFLazyLoader.IS_LAZY is True
        assert BLFLazyLoader.IS_LAZY is True

        assert is_lazy_loader(object.__new__(MDFLazyLoader)) is True
        assert is_lazy_loader(object.__new__(BLFLazyLoader)) is True

    def test_orthogonal_to_is_grouped_loader(self):
        class _LazyTabularDouble:
            LOADER_TYPE = "csv_lazy"
            IS_LAZY = True

        double = _LazyTabularDouble()
        assert is_lazy_loader(double) is True
        assert is_grouped_loader(double) is False

    def test_grouped_stub_compat_and_explicit_override(self):
        class _MdfStubNoFlag:
            LOADER_TYPE = "mdf"

        class _BlfStubNoFlag:
            LOADER_TYPE = "blf"

        class _MdfExplicitFalse:
            LOADER_TYPE = "mdf"
            IS_LAZY = False

        assert is_lazy_loader(_MdfStubNoFlag()) is True
        assert is_lazy_loader(_BlfStubNoFlag()) is True
        assert is_lazy_loader(_MdfExplicitFalse()) is False

    def test_reexport_identity_and_no_heavy_imports(self):
        assert config_is_lazy_loader is is_lazy_loader

        repo_root = Path(__file__).resolve().parents[2]
        code = (
            "import sys; "
            "from src.data.loader_caps import is_lazy_loader; "
            "assert 'pandas' not in sys.modules; "
            "assert 'numpy' not in sys.modules; "
            "assert 'src.data.loader' not in sys.modules; "
            "assert is_lazy_loader(None) is False"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
