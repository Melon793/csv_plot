"""loader 能力谓词：与 ``is_grouped_loader`` 正交分离的零重依赖入口。

分工边界：
- ``is_lazy_loader(loader)`` —— 存储/取数能力语义：数据不在内存全量驻留
  （``loader.df is None``），取数必须走 ``get_series`` / ``get_value_from_name``
  / ``get_xy_arrays``。``MDFLazyLoader``、``BLFLazyLoader`` 与未来的
  ``ColbinLazyLoader`` 为 ``True``；``BaseDataLoader``（CSV 内存模式 / Excel）
  及未声明 ``IS_LAZY`` 属性的替身为 ``False``。
- ``is_grouped_loader(loader)`` —— 格式/组语义（MDF / BLF）：按组拥有独立
  时间轴、数值表走分组 tab 模式，与「是否惰性」相互独立。

本模块仅重导出 ``src.core.config.is_lazy_loader``，严禁导入 pandas / numpy /
各具体 loader 实现，避免破坏启动期惰性导入守卫。
"""

from __future__ import annotations

from src.core.config import is_lazy_loader

__all__ = ["is_lazy_loader"]
