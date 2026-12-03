# AstroScout 中文快速开始

AstroScout 是面向天文瞬变源及运动目标的自主科研系统。它不仅搜索天体，还保存科学证据，按照观测版本重新评价结论，并主动选择下一项核验任务。

当前版本为 0.7.0rc1 研究预发布。先安装和运行离线测试，再按实际需求选择公开数据查询。安装不会自动启动巡天或提交报告。

```bash
git clone https://github.com/haohan-sun/AstroScout.git
cd AstroScout
git checkout v0.7.0rc1
python -m venv .venv
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境，Linux/macOS 使用 `source .venv/bin/activate`。

```bash
python -m pip install -e ".[test,research]"
python -m pytest -q
astroscout-bot --help
```

本地天文图像、公开 Rubin/ZTF 警报、SOHO/CCOR 日冕仪 FITS 与持久化核验分别有独立入口。完整命令见[英文主页](../README.md)。

启用统一科研调度之前，先准备私有候选档案和单独的状态目录。不要将未上报目标、凭据或运行数据库提交到公开仓库。试运行模式需要显式 --live 和 --unified-budget，不修改正式评级或上报队列。

[部署说明](../deploy/README.md) · [统一运行引擎](unified_runtime.md) · [发布运维说明](release_operations.md) · [研究论文](../papers/astroscout-ii/main.tex)
