# Python 虚拟环境

虚拟环境用于为每个项目创建独立的依赖隔离空间，避免不同项目的第三方包版本互相冲突。

在项目目录下执行 `python -m venv .venv` 即可创建一个名为 .venv 的虚拟环境。
Windows 下激活脚本位于 `.venv\Scripts\activate`，macOS 与 Linux 下使用 `source .venv/bin/activate`。

激活后再用 `pip install` 安装的依赖只会写入当前虚拟环境，不会污染系统 Python。
退出虚拟环境执行 `deactivate`。

删除虚拟环境只需直接删除对应的 .venv 目录，不影响系统 Python 解释器本身。
