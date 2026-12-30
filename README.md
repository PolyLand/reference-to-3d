# reference-to-3d

这是一个面向 Blender 的 Codex 技能，适合根据照片、装配图或多视角资料建立可编辑模型，也适合对已有模型做局部返修。它把参考视角、建模依据和复拍方法串起来，让下一轮修改可以在同一个机位上核对。

[技能入口](skills/reference-to-3d/SKILL.md) · [几何与定标](skills/reference-to-3d/references/geometry.md) · [灰模与蒙版](skills/reference-to-3d/references/inspection.md) · [线稿与法线](skills/reference-to-3d/references/drawings-and-normals.md)

## 怎么用

将仓库中的 `skills/reference-to-3d` 整个目录复制到目标项目的 `.agents/skills/`，或用户的 `~/.codex/skills/`。目标目录应直接包含 `reference-to-3d/SKILL.md`。如果已有同名技能，先比较两版的文件。脚本之间有导入关系，升级时保持整套版本一致。

在 Codex 中可以这样发起任务。

> 用 $reference-to-3d 对照这两张照片修一下杯柄，保留杯身。先把修前、修后的正面和斜侧面灰模放在一起，再检查把手内侧的空隙。

> 用 $reference-to-3d 检查台灯从展开到折叠的过程。复用侧面和俯视机位，分别核对灯臂的运动范围和底座的位置。

## 有环视图或曲面附件时

- [转台定标](skills/reference-to-3d/references/turntable.md)可从标记过的同名点估计相对位置，给定已知实长后换算距离。可锁定已有透视相机，也可在明确方位、主点和转台条件下估计共用焦距或仰角。普通图纸直接走线稿流程。
- [分段构面与安装](skills/reference-to-3d/references/section-fittings.md)提供 NumPy 示例，用独立截面构造带厚度的壳体，将刚性小件放回实际三角面。
- [缺陷记录与独立复核](skills/reference-to-3d/references/revision-check.md)说明如何用交付文件复查原位置、接触与运动，分别记录局部改善和退步。

## 只复核图像时

[OpenCV 复核指南](skills/reference-to-3d/references/vision.md)包含任务文件示例。可以从同一机位的局部图找孔心候选、测卡箍边缘、重复周期及颜色覆盖，用真实错例检查是否有效。角度很多时，先找匹配候选，再用未参与拟合的部件检查机位。相机试算和局部测量不写回模型。

图像工具为可选依赖。新建普通 Python 环境后可用 `python -m pip install -r requirements-vision.txt`。已有提供 SIFT 和 USAC_MAGSAC 的 OpenCV 4 时直接复用，避免混装。只用原有工具时安装原来的 `requirements.txt` 即可。未安装 OpenCV 时自动跳过该组测试。

## 适用边界

- 日用品、家具、带孔薄壳、工业产品和多件装配可以直接复用定标、截面、负空间、装配姿态与复拍流程。
- 对玩偶和有机形体，可以用它检查外轮廓、比例、对称性和曲面折痕。五官解剖、表情肌肉、毛发和布料模拟仍需专门的造型方法。
- 模型作者或代理负责根据参考决定截面、约束和分件。脚本提供曲面构造、测量和渲染工具。单张照片无法唯一确定背面和厚度，比较前先统一坐标、照相机和裁框。测原位偏差时保留原图，另做的配准只用于排查机位。普通照片需要先分割才适合用作蒙版。
- 动作、材质、GLB 和实时展示有检查建议。没有打包绑定系统、自动装配求解器或网页播放器。

## 实测

使用独立构造的模型验证，未使用原项目模型或装配脚本。橙色表示仅修前可见，蓝色表示仅修后可见，深灰表示共有区域。

| 圆肚陶杯 | 铰接台灯 |
| --- | --- |
| ![杯柄内收的轮廓叠图](examples/cup.png) | ![灯臂展开与折叠的侧面叠图](examples/lamp.png) |
| 同一高度的正面间隙由 130 像素变为 56 像素，杯身对照区无变化。 | 灯臂转动后，整灯侧面轮廓高度从 394 像素降至 164 像素。单独检查底座，侧面和俯视均无变化。 |

陶杯使用安装版，台灯使用项目版。两者都用 `render_clay.py` 复用机位并用 `compare_masks.py` 计分。杯柄间隙通过另行测量透明区域得到。另一次[灯座对照试验](examples/lamp-control.png)故意沿侧面相机的视轴移动灯座，侧面仍完全重合，俯视能看到 16 像素的偏移。单个投影重合不能证明三维位置一致。

## 运行工具与测试

普通 Python 的工具依赖可在虚拟环境中安装。只用蒙版比较时安装 Pillow 即可。曲线用 NumPy，投影用 NumPy 和 Pillow，线稿测量和转台定标还用到 SciPy。截面与安装工具只需 NumPy。灰模、线稿和法线渲染脚本由 Blender 后台执行，使用 Blender 自带的 Python。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

将 Blender 放在 PATH 中或设置环境变量 `BLENDER_EXE` 指向可执行文件。缺少 Blender 时，运行普通 Python 测试，跳过原生场景测试。完整测试会在空白场景创建带瓶盖和倒角的瓶身，验证相机复用、透明灰模、可见线稿与两种法线着色。测试输入和输出放在临时目录，仓库无需附带 .blend 文件。

已在 Windows、Blender 5.3、Python 3.13 下验证。Blender 5.3 对部分 `use_nodes` 调用发出弃用警告，后续版本需重新验证。

## 版本

- `project-snapshot` 保存原项目版，含四个工具脚本。
- `installed-snapshot` 保存本机安装版，新增图纸边线测量、线稿与法线渲染等功能。
- `main` 以安装版为基础，提供项目外的测试与用法说明。可用 `git diff project-snapshot installed-snapshot -- skills` 查看两版差异。

## 许可证

本仓库采用 [MIT 许可证](LICENSE)。使用、修改或分发本仓库内容时，请保留版权声明和许可声明。
