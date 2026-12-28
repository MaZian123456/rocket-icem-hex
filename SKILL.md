---
name: rocket-icem-hex
description: "为火箭或运载器外流场检查 CAD、按特征划分 ICEM 多块全六面体结构网格，或修复已有网格。适用于喷管、栅格舵与多摆角、近壁层、共形分块、远近场间距突变、减量与质量复核。支持 ICEM 工程恢复、Fluent MSH 与 Pointwise CGNS 交付及离线表面和体切面预览。Rocket multiblock HEX8 meshing, wake spacing, sheet counts, and ICEM pre-mesh verification."
---

# 火箭全六面体结构网格

把交付目标落实到**流体占据的区域、可追踪的结构块、共节点连接、真实导出的坐标和可恢复的工程**。用户已有几何、质量门槛、首层要求、命名、磁盘上限、求解器和交付格式优先。每次换几何都重新核对开口、单位和位置。

**每次画完网格，都在每个工况的工程文件夹交付一份 [交互预览](references/preview.md) `preview.html`。** 包括单一工况、所有摆角和重新导出的网格。使用该工况实际成品生成可旋转、缩放、按分区显隐的四边形表面网格和可选的真实体网格切面。常用切面须能双击离线查看。

## 先确定实际任务

1. 列出输入文件、单位、装配坐标、来流方向、计算区域、必须保留的薄壁和开口。区分正在使用的最新几何、旧版对照和辅助几何。读取零件与曲面，检查连通、法向、修剪边、窄缝、重复体和交叠。记录源文件摘要。对单位和流体边界存在实质歧义时，先查现有工程和说明，再向用户确认。
2. 在轴向、横向和舵局部坐标下看截面。用种子连通和截线检查喷口、深处截面、格孔、舵轴间隙、内腔是否真正通向预期区域。依据 CAD 和用户说明定义哪些口连通、哪些设计算截面。旧模型上的封盖不能自动沿用。
3. 估算拓扑、单元数、各文件大小以及并发峰值。按指定工况先做检查版。用户要求单角度验收时只改该角度，保持原版与其他角度不变。未限定范围的多摆角任务先选一个最大摆角和一个小型高风险组合区验证路线。全量启动前检查目标盘、临时目录、内存提交余量和显存。参见 [分块与近壁设计](references/blocking.md) 和 [验证及磁盘管理](references/delivery.md)。

## 分块再布点

- 首版先做贯穿近壁、转向块、轴向两端与远场侧面的局部试网。在近轴、贴近箭体和外圈分别检查多列，保留接口前后各几层。按拓扑计算完整方案的预算，查最差线的可用弧长能否接上两端间距，再铺全网。参考[两个摆角的改版结果与局限](references/farfield-cgns.md#两个摆角的体内过渡与减量)。
- 整机起步、减量和短格突接长格时，先按 [共享方向、过渡层和成品诊断](references/transition-design.md) 设计。由真实共边识别必须同步改动的方向，计算精确区间预算，按各条线的实际起讫间距确定可行层数。保留受保护的近场细节，把省下的一部分单元用于两端渐变。端面、侧面和交界共同调整，防止突变转移。
- 改圆柱远场、控制层数与增长率、处理端面接缝或为 Pointwise 交付检查版 CGNS 时，先读 [圆柱远场与 CGNS](references/farfield-cgns.md)。按原坐标单位确定半径、轴线、总高和两端坐标。分开检查整张外表面、端侧接缝及体内过渡。用 [外场面网格检查](scripts/outer_transition.py) 定量查线束与跳变。

- 用户要求保持原版质量时，先存一份同口径的基准，包括最小值、分布、均值和极值位置。优先只改远场网格带的节点和区间数，先估算整带的格数影响。同时检查圆柱弦角、接缝、远场面的边长比、体单元长宽比和邻接体积比。若表面变规整却导致体内质量明显下降，退回原版局部调整。详见[两次改动的复盘](references/farfield-cgns.md#0-工程的两次调整)。
- 先建特征环、局部轴系和相邻面表，再分配整条网格带的区间数及方向。每块都应有有序的 I、J、K 索引。共享面必须能逐点通过两轴交换和正反向变换对应。保留块到单元及边界分区的映射，用于反查最差单元。
- 箭体沿母线分段扫掠。喷管的内壁、唇口、外壁与深处截面分开布线，圆心用方核和周围 O 形块避开轴线退化。格孔沿真实通道扫掠，薄壁两侧独立约束，舵轴与固定支架分别建块。远场逐层过渡，细线需要收束时显式构造共形过渡块。
- 先做好共用壁面与边，再做体插值。可用 [mapped.py](scripts/mapped.py) 的 `layers` 分配法向层距，`tfi` 从六个共同边界面生成块内初值，`assemble` 检查显式接口、传播方向并装配小型试块。由三角面拆四边形再拉伸得到的 HEX8，不能凭单元类型就认定满足沿特征连续布线的要求。
- 按用户指定的层数同时约束近壁层。每层沿本层入口面法向统计，报告完整覆盖数量、厚度范围和两两增长率。三层之后允许放粗时，在窄缝和锐角保留必要分辨率。固定受保护层再调后续网格。首层按每个壁面四边形与对面的面心位移在该壁面法向的投影统计。对转角、薄唇、近接面和轴根设置独立约束。先固定几何及接口，调整层厚和增长率，再对体内自由点做带正雅可比约束的光顺。可用 [patch_smooth.py](scripts/patch_smooth.py) 在正体积小区试算受限光顺，它锁定边界所在整层单元并拒绝质量退化的步长。任何局部改动都要检查相邻整圈单元，并保留可恢复版本至验收。
- 多摆角先核实每套 CAD 的真实刚体位姿。对固定铰轴可用 [hinge.py](scripts/hinge.py) 从对应点反算有符号转角，区分每片舵的局部正向。固定结构和拓扑符合条件时可共享，随动块一起变换，交接区按每个姿态重建或光顺。逐工况回读及验收，逐角记录结果。不要把角度字符串或局部试块的合格数据当作整网结果。

## 验收顺序

1. **拓扑**。查 HEX8 八个不同顶点，每格六面，内部面双归属且环序相反，边界面单归属，流体连通分量符合物理预期，边和顶点邻域成流形。核对每一格孔与每一喷口的入口、出口、深处截面和对面追踪。检查漏接、穿透、自交和意外封堵。
2. **几何和质量**。逐格查有向体积、雅可比及其内部正性、邻面几何、首层法向高度和与 CAD 的偏差。报告最小值、低分位、低质数量、最差位置。区分 ICEM Pre-Mesh Quality、D27、角点缩放雅可比和 Fluent 正交质量。正性未证实的单元要细分检查或返修。
   - 对多块扫掠区，从真实边界面[沿对面逐列追踪](scripts/pitch_audit.py)。跨越接缝取多层，核对四条纵向边、法向厚度和体积的相邻比。查看最差轨迹与实际切面，比较同物理范围的峰值、P99 和受影响列数。用同一口径对照改动前后的低质量单元数及占比。
   - 同时用[全场膨胀比](scripts/hex_expansion.py)扫所有内面。按体单元统计均值、P95、P99、P99.9、极值位置和超限比例。端部网格线已平缓时仍要查舵区、支腿转角及细缝，避免局部恶化被均值掩盖。
   - 把上面两项与[远场面检查](scripts/outer_msh.py)一起执行。读最终 MSH 时合并端面、侧面与接缝。比较相邻宽度和面积的 P99、P99.9、峰值及成片分布。若跨越整圈，按真实共边[试算同一排的联动位移](scripts/band_shift.py)，向体内逐层减弱，再查角区、内部各层和原有质量下限。
   - 只在孤立峰值处试用[小块过渡调整](scripts/transition_patch.py)，保留完整邻域、壁面保护和回退记录。若整圈都出现短格跳至长格，回到整组区间数与站位设计。
3. **文件**。按交付格式实际回读。CGNS 检查版要核对全部坐标、单元、外法向四边形、边界类型、范围及长度单位，说明接收端得到的是多区结构块还是单区 HEXA_8。交付 ICEM 和 MSH 时，从导出的工程和 MSH 重新读取。验证实际节点、单元、面、分区、坐标单位、首层和质量。经内部节点优化的分块要保留能恢复这些坐标的原生预网格。使用新 ICEM 进程复开 PRJ，检查块数、未结构化块数、预网格单元数及再导出的一致性。按[复开测试](references/delivery.md#复开测试)对比回写前后的节点和全部实体记录，防止静默漏块。用户不需要流场迭代时，仅做读入和网格诊断。
4. **生成并验收预览**。按 [预览流程](references/preview.md) 用 [生成器](scripts/preview.py) 读取本工况最终 MSH。仅有 CGNS 时，使用 [已回读数组适配器](scripts/hex_preview.py) 生成内置切面版本。按实际几何配置整机和局部视图，覆盖喷管内外壁、栅格舵薄壁和首层等存在的特征。切面从内部面与边界面求交，保留局部放大、平移和测距。保留兼容 MSH 时提供自定义坐标与物面取点剖切。执行 [回读核对](scripts/verify_preview.py) 并从最终路径用浏览器逐个离线复开，确认摆角与数据匹配、表面和切面可用。网格变化后重新生成。
5. **交付与清理**。每个工况验收后释放本次生成且无后续依赖的临时文件。保留输入、用户资产、跨角度基础数据、最终工程的全部依赖及每工况的预览页。按约定精简交付，说明坐标单位、恢复方式、默认边界和验证范围。只有实际核验通过的检查才能写为通过。

## 快速复现

在技能目录执行以下命令。脚本使用 Python 3.10+，除磁盘预算脚本外需要 NumPy。大型拓扑和有限体积检查建议使用 Numba 加速。先用当前 Python 导入确认，必要时仅在为网格项目准备的隔离环境中安装兼容的 NumPy 和 Numba。缺少 Numba 时小样仍能运行，全尺寸检查会非常慢。演示为五块开口渐扩管，参数和边界类型仅用于回归测试。输出目录必须是一个新路径。

```powershell
python scripts/test_skill.py
python scripts/test_preview.py
python scripts/test_transition.py
python scripts/outer_transition.py --test
python scripts/hex_preview.py
python scripts/duct_pilot.py pilot --export
python scripts/lattice_pilot.py --angle 20
python scripts/nozzle_pilot.py --export nozzle
python scripts/hexcheck.py pilot/points.npy pilot/cells.npy --walls pilot/walls.npy --height 0.25 --rel 0.01 --min-d 0.1
python scripts/topology.py pilot/cells.npy --nodes 30645 --scratch pilot
python scripts/verify_pilot.py pilot/project
python scripts/pair_audit.py pilot/project pilot/project/grid.msh
python scripts/wall_layers.py pilot/project/grid.msh --scratch pilot --walls WALL_DUCT --depth 4
python scripts/msh_audit.py pilot/project/grid.msh --scratch pilot --walls WALL_DUCT --height 0.00025 --min-d 0.1
python scripts/preview.py pilot/project/grid.msh pilot/project/preview.html --scratch pilot
python scripts/verify_preview.py pilot/project/grid.msh pilot/project/preview.html --recompute
```

[工程配对检查](scripts/pair_audit.py) 在没有原分块脚本和节点对照表时，直接核对同一工况的 BLK 角点、区间数、各区面数与 BMesh、MSH 的全部点坐标，防止多摆角交付中混入其他工况的文件。

[单区 CGNS 的 Pointwise 复核](scripts/pointwise_cgns.glf) 可在已配置许可的独立批处理进程里核对节点、全部体单元和分类统计。按[使用说明](references/farfield-cgns.md#在-pointwise-复核单区-cgns)从本机版本的小样开始，实测导入峰值后再逐个验证成品。

[独立 MSH 检查](scripts/msh_audit.py) 从成品的面环和两侧单元编号重建 HEX8，不需要原来的分块、节点表或优化缓存。只支持本技能写出的经典三维双精度单流体格式。先用 `--list` 查看分区和空间估计，按项目指定物理壁面。输入 MSH 的长度按米处理。[有限体积质量检查](scripts/fv_quality.py) 可独立估算正交质量和相邻体积比。用户需要 Fluent 的全网极值时，按[验证及磁盘管理](references/delivery.md)做整网或完整分批核验，标明软件版本和统计范围。

[近壁层检查](scripts/wall_layers.py) 沿对面追踪后续单元，按物理壁面分区统计局部法向层高比，给出峰值对应的壁面位置。即使首层高度全部合格，也要检查后续层的增长。

[格孔算例](scripts/lattice_pilot.py) 包含 6 个通孔和可绕行的外流场。[通道检查](scripts/passages.py) 按指定入口和出口逐线追踪相对面，可发现整体仍连通但某个孔被封堵的情况。曲折或变拓扑通道另需分段追踪或使用按孔隔离的连通检验。

[喷管口算例](scripts/nozzle_pilot.py) 让外部流体、喷口、内通道和唇缘共用网格线。它故意把深处的计算截面与喷口分开，用逐面追踪检出误封的喷口。

[示例构造](scripts/duct_pilot.py) 生成解析锥面和有序节点。[小样导出](scripts/export_pilot.py) 输出 ICEM 22.1 工程和经典双精度 Fluent 网格。[回读检查](scripts/verify_pilot.py) 核对小样 MSH 的每个面和预网格的节点映射。按 [交付说明](references/delivery.md) 在工作副本上运行 [reopen.rpl](scripts/reopen.rpl)，再加 `--roundtrip` 比较 ICEM 重新保存的预网格。复杂整机需针对实际几何建块，并将大数组改为分段或磁盘映射处理。模板不包含特定火箭的几何和硬编码部件编号。
