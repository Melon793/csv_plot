"""统一数据加载器路由工厂（零重依赖顶层导入）。

所有 loader 实现与 COLBIN 转换器均在调用点按需惰性导入，避免污染冷启动。
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_EXCEL_EXTENSIONS = frozenset({".xlsx", ".xlsm"})
_MDF_EXTENSIONS = frozenset({".mf4", ".mdf", ".dat"})
_MB_BYTES = 1024 * 1024


def _should_use_lazy_csv(file_path: str, *, allow_lazy_convert: bool) -> bool:
    """判定当前文件是否应走 COLBIN 惰性转换路径。"""
    if not allow_lazy_convert:
        return False
    from src.core.settings import AppSettings

    settings = AppSettings()
    if not settings.is_lazy_csv_enabled():
        return False
    min_bytes = settings.get_lazy_csv_min_mb() * _MB_BYTES
    try:
        file_size = os.path.getsize(file_path)
    except OSError:
        return False
    return file_size >= min_bytes


def _build_fast_loader(
    file_path: str,
    *,
    desc_rows: int | None,
    sep: str | None,
    has_unit: bool | None,
    encoding: str | None,
    chunksize: int | None,
    allow_gc: bool,
    _progress,
    fast_loader_cls,
):
    if fast_loader_cls is None:
        from src.data.loader import FastDataLoader

        fast_loader_cls = FastDataLoader

    kwargs: dict = {
        "desc_rows": desc_rows,
        "sep": sep,
        "has_unit": has_unit,
        "encoding": encoding,
    }
    if chunksize is not None:
        kwargs["chunksize"] = chunksize
    if _progress is not None:
        kwargs["_progress"] = _progress
    if not allow_gc:
        kwargs["allow_gc"] = False
    return fast_loader_cls(file_path, **kwargs)


def create_loader(
    file_path: str,
    *,
    desc_rows: int | None = 0,
    sep: str | None = ",",
    has_unit: bool | None = True,
    encoding: str | None = None,
    sheet_name: str | None = None,
    is_excel: bool = False,
    db_paths: list[str] | None = None,
    bindings: dict[int, frozenset[str]] | None = None,
    aliases: dict[int, str] | None = None,
    allow_lazy_convert: bool = False,
    chunksize: int | None = None,
    allow_gc: bool = True,
    _progress=None,
    _should_cancel=None,
    _stats: dict | None = None,
    fast_loader_cls=None,
    mdf_loader_cls=None,
    blf_loader_cls=None,
    excel_loader_cls=None,
):
    """根据扩展名、开关与文件大小统一构建合适的 loader 实例。

    - Excel（``.xlsx`` / ``.xlsm`` 或 ``is_excel=True``）始终走内存 ``ExcelDataLoader``。
    - ``.blf`` 走 ``BLFLazyLoader``。
    - ``.mf4`` / ``.mdf`` / ``.dat`` 走 ``MDFLazyLoader``。
    - 其余文本类数据：仅在 ``allow_lazy_convert=True``、开关开启且文件大小达到阈值时，
      流式转换为临时 COLBIN 并返回 ``ColbinLazyLoader``；任何转换/打开异常都会清理
      临时目录并回退为 ``FastDataLoader``，同时在返回对象上挂接
      ``_lazy_fallback_reason`` 供状态栏非模态播报（D10）。
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext in _EXCEL_EXTENSIONS or is_excel:
        if excel_loader_cls is None:
            from src.data.excel_loader import ExcelDataLoader

            excel_loader_cls = ExcelDataLoader
        kwargs: dict = {
            "sheet_name": sheet_name or 0,
            "desc_rows": desc_rows,
            "has_unit": has_unit,
        }
        if _progress is not None:
            kwargs["_progress"] = _progress
        return excel_loader_cls(file_path, **kwargs)

    if ext == ".blf":
        if blf_loader_cls is None:
            from src.data.blf_loader import BLFLazyLoader

            blf_loader_cls = BLFLazyLoader
        kwargs = {"db_paths": db_paths}
        if bindings is not None:
            kwargs["bindings"] = bindings
        if aliases is not None:
            kwargs["aliases"] = aliases
        if _progress is not None:
            kwargs["_progress"] = _progress
        if _should_cancel is not None:
            kwargs["_should_cancel"] = _should_cancel
        if _stats is not None:
            kwargs["_stats"] = _stats
        return blf_loader_cls(file_path, **kwargs)

    if ext in _MDF_EXTENSIONS:
        if mdf_loader_cls is None:
            from src.data.mdf_lazy_loader import MDFLazyLoader

            mdf_loader_cls = MDFLazyLoader
        if _progress is not None:
            return mdf_loader_cls(file_path, _progress=_progress)
        return mdf_loader_cls(file_path)

    if _should_use_lazy_csv(file_path, allow_lazy_convert=allow_lazy_convert):
        from src.data.colbin_converter import convert_csv_to_colbin
        from src.data.colbin_lazy_loader import ColbinLazyLoader
        from src.data.temp_cache_dir import TempCacheDir

        TempCacheDir.register_atexit()
        temp_dir = TempCacheDir.create()
        try:
            convert_csv_to_colbin(
                file_path,
                temp_dir.path(),
                desc_rows=0 if desc_rows is None else desc_rows,
                sep="," if sep is None else sep,
                has_unit=True if has_unit is None else has_unit,
                encoding=encoding,
                progress_cb=_progress,
            )
            return ColbinLazyLoader(file_path, temp_dir)
        except Exception as exc:
            temp_dir.cleanup()
            logger.warning(
                "CSV 惰性转换失败，回退至内存模式加载 (%s): %s",
                file_path,
                exc,
                exc_info=True,
            )
            mem_loader = _build_fast_loader(
                file_path,
                desc_rows=desc_rows,
                sep=sep,
                has_unit=has_unit,
                encoding=encoding,
                chunksize=chunksize,
                allow_gc=allow_gc,
                _progress=_progress,
                fast_loader_cls=fast_loader_cls,
            )
            mem_loader._lazy_fallback_reason = f"{type(exc).__name__}: {exc}"
            return mem_loader

    return _build_fast_loader(
        file_path,
        desc_rows=desc_rows,
        sep=sep,
        has_unit=has_unit,
        encoding=encoding,
        chunksize=chunksize,
        allow_gc=allow_gc,
        _progress=_progress,
        fast_loader_cls=fast_loader_cls,
    )
