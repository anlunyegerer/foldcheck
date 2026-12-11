"""FoldCheck 测试包。

测试可以从仓库根目录用标准库 unittest 运行::

    python -m unittest discover -s tests -t .

这里的 ``sys.path`` 修补是为了让测试在**任何**工作目录下都能导入
``foldcheck`` 包 (``-t .`` 已经把仓库根加进了 ``sys.path``, 这里只是
重复保险, 不会产生副作用)。
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
