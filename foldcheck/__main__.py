"""``python -m foldcheck`` 的入口。

等价于直接调用 ``foldcheck`` 控制台脚本 (见 ``pyproject.toml`` 的
``[project.scripts]``)。
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
