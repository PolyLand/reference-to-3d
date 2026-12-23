# 固定机位实渲与蒙版比较

两个工具可以独立使用。例中的 `SKILL_DIR` 指本技能所在的文件夹，`blender` 可换成已安装的 Blender 可执行文件路径。输入工程、对象名和输出位置由项目指定。

## 原生灰模复拍

[render_clay.py](../scripts/render_clay.py) 通过 Blender 后台运行。从给定对象及子级、集合或可见场景中提取当前视图层在指定帧求值后的多边形表面，另建临时影棚，统一赋予中性材质。输出透明 RGBA PNG 和 `cameras.json`。输入工程保持原文件内容。

```text
blender -b chair.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Chair --front=-Y --views front,rear,left,right,top,front-left --size 960x800 --out check/before
blender -b chair-revised.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Chair --reuse check/before/cameras.json --out check/after
```

预设视图按 Blender 的 Z 向上，可设机首为 ±X 或 ±Y。左、右均按物体自身定义。首轮按指定对象设立正交机位，同一组使用相同投影尺度。复拍读取旧版相机、像素宽高比、灯位基准和尺度，保留对象在画面上的真实位移。首次跨姿态取景时为整个动作留足空间，可从动作范围较大的一帧建机位，也可在工程中先设好相机。

已有配准相机时可直接用它的世界变换、焦距或正交尺度、传感器和镜头偏移。输出使用原场景的像素宽高比及百分比后的分辨率。多台相机重复传入 `--camera`，清单保存每张图的相机名。

```text
blender -b desk-lamp.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --collection "Lamp assembly" --camera "Reference side" --frame 24 --out check/side
```

范围可以选 `--root`、`--collection` 或 `--all-visible`。全场景模式会把可见地台等多边形也算作主体。工具保留常见可求值曲线、网格修改器及集合实例的形状，快照采用当前视图层的求值精度。若最终外观依赖渲染专用细分、着色器位移、毛发、体积、镜头畸变、景深或合成裁切，用原项目的渲染入口复拍，保留相同取景。自动建立的正交机位适合检查版本差异。对照片测量时，先独立完成相机配准。

## 用留出的实拍复核机位和造型

实拍角度充足时，在定形前留出一张能区分争议形状的照片。用待查部位以外、分布较开的稳定点定这张图的相机，另留一个可辨的定位点复核机位。只有单张照片时，可留一段边线做同图复核，结论限于该投影。

1. **先用锁定机位读数。** 在原片上标出复核点与待查特征。用保存的 `cameras.json` 和相同裁框复拍修前、修后两版，各自与原片比较。分别记录定位点偏差和局部形状偏差，并将这张图的结果与用于定形的视图分列。
2. **机位有疑问时，只改相机再测一次。** 复制相机及其数据，固定同一版几何、装配姿态和图像坐标。仅用定机位的稳定点微调仍不确定的参数，例如方位角。用 `--camera` 指定副本，另选输出目录，记录参数改变量。复核点和争议边线都留到调完再量。
3. **看偏差在哪里消失。** 若复核点和争议边线都明显改善，且变化超过原图的定位误差，优先回查定标。若邻近定位边已贴合而弧线中段仍偏，转查截面、安装姿态或遮挡。稳定点不足时保留两种解释。正式对比保留锁定机位读数。确认定标有误后，用修正机位重拍两版。若随后依据留出图改形，记录它已参与该特征的修订。

## 比较已对齐的图像

[compare_masks.py](../scripts/compare_masks.py) 使用普通 Python 和 Pillow。输入同尺寸、同像素网格的二值／灰度前景蒙版，或带透明背景的渲染图。实物照片先分割主体，底座、投影和被遮区域可以另做计分范围。工具保留输入坐标，不会自动平移、缩放或拟合轮廓。

```text
python "SKILL_DIR/scripts/compare_masks.py" check/before/front.png check/after/front.png --overlay check/front-diff.png --json check/front.json
python "SKILL_DIR/scripts/compare_masks.py" photo-mask.png check/side/camera-01.png --include-mask visible-region.png --roi 80 120 200 150 --overlay check/handle-diff.png
```

- 自动模式优先用有透明信息的 alpha，其次用灰度蒙版。对不透明彩色输入需明确指定 `--reference-channel luma` 或 `--candidate-channel luma` 才会按亮度切分。可以显式选 `alpha`。明亮背景的普通照片应先单独分割。
- 默认阈值 128，等于阈值的像素也算前景。`--include-mask` 用亮度，白色区域计分。`--roi X Y W H` 使用原图左上原点。两种范围可以相交。叠图中深灰为共有、橙为仅参考拥有、蓝为仅候选拥有，裁框外及排除区为灰色。
- JSON 给出两侧前景外框、交集、并集、各自多出像素、IoU、前景精确率和召回率。外框为原图坐标，右下端不含该像素。有效范围内两图都无前景时，IoU 为 `null`。按视角和局部区域分别解释，阈值与边界分割误差一并记录。
- 前后版本的差异图显示哪里发生了变化。要说明是否更贴近实物，应把前后两版分别与同一实物蒙版比较。剪影相同的内凹、厚度或遮挡深度还需要侧面、截面或零件隔离图。
- 有扫描深度或原始渲染法线时，先统一坐标系、深度定义和单位，在共同可见且有效的区域分别读深度差、法线夹角。把误差图与同机位灰模、轮廓叠图并排查看。由单张照片估算的图标明来源，作为定位疑点的线索。

陶壶样件只拉长了壶嘴。用同一台正交相机渲染两版，比较整幅前景时 IoU 为 97.0%，在预先圈出的壶嘴区域为 78.1%。局部叠图能定位改动，是否符合实物还要看相同视角的参考照片。

![陶壶两版的同机位渲染、壶嘴局部和轮廓叠图](spout-comparison.png)
