# Rocket ICEM Hex

面向火箭外流场的 Codex 技能，支持 ICEM 多块全六面体结构网格设计、近壁层与远场过渡调整、网格减量、质量核验和离线交互预览。

## 安装或恢复

使用有权访问本私有仓库的 GitHub 账号登录 GitHub CLI。在 PowerShell 里执行以下命令，目标目录应为空或尚未创建。若已有同名技能，请先保留现有版本并在其他目录对比。

~~~powershell
gh repo clone MaZian123456/rocket-icem-hex "$HOME\.codex\skills\rocket-icem-hex"
~~~

重新打开 Codex 会话，使用 `$rocket-icem-hex` 调用技能。入口为 [SKILL.md](SKILL.md)。

## 主要内容

- [几何分块与近壁层](references/blocking.md)
- [跨块间距、整圈节点调整与减量](references/transition-design.md)
- [圆柱远场与 Pointwise CGNS 检查](references/farfield-cgns.md)
- [交互预览](references/preview.md)
- [工程回读、质量验收与磁盘管理](references/delivery.md)

## 检查安装

使用 Python 3.10 或更高版本和 NumPy。大型网格建议安装匹配的 Numba。在仓库根目录运行以下命令。

~~~powershell
python -B -m unittest discover -s scripts -p "test_*.py"
~~~

仓库包含技能说明、案例复盘、脚本及预览模板。实际工程需要自行提供几何与边界条件。执行 ICEM 或 Pointwise 原生检查需要相应软件及许可。
