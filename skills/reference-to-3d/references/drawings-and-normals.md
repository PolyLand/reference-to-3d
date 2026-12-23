# 从拼装图校对零件和曲面

## 用整机图定姿态，用拆件图查形状

先确定版本、零件号、左右侧和装配状态。对站立的机器人，从成品正视和侧视图量顶点、脚底、骨盆和躯干中线，以及同一高度的胸宽、腰宽。把两脚放回同一地面，看偏斜发生在哪一级关节。确认姿态后再改壳体，保留设计中有依据的不对称。

爆炸图可能为露出接口而转动、移开或局部放大零件。优先用孔心、铰轴、安装面和另一视图确定观察方向、画面位置和统一尺度。保留几个独立特征或整机另一视图验算。记录页码、裁框在原页的坐标、原图像素尺寸、配准锚点，以及修前和修后实际工程的版本或文件摘要。两版共用相机和裁框。若扫描发生拉伸，先用图纸自身的已知尺寸校正整张图，再对两版应用同一变换。单视图未约束的背面、厚度和配合量可留作待测。

## 用胶板的构造思路修形

- **腰身或壳体偏窄。** 实物改造可在中央插入胶板来加宽。在模型中先固定球心、轴颈和配合面，只在量出偏窄的截面增加宽度。装回两侧壳、管路或活动片，从正侧两面检查包络与净空。[アクシズてんちょう的腹部改造](https://hjweb.jp/article/502766/)
- **成对的覆板和开口。** 模型师可以用遮盖带拓下边界，用第一块胶板作第二块的样板。建模时让左右件共用基准截面，再单独处理有证据的非对称特征。壳面连续时先建立完整母面，再切窗、定边厚。切边继承母面曲率，设计上的折边有独立的面。[nishi 的拓形与左右复制示范](https://hjweb.jp/article/1007881/)

## 让 Blender 画可见边

在修前工程中先配好图纸相机。`SKILL_DIR` 代表本技能目录。下面的 `Housing` 和 `Drawing` 分别替换为零件根对象和已配准的相机名。[渲染脚本](../scripts/render_clay.py)

```text
blender -b before.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Housing --camera Drawing --mode lines --out check/before
blender -b after.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Housing --reuse check/before/cameras.json --mode lines --out check/after
```

输出 `camera-01-lines.png`。Freestyle 在白底上画可见剪影、开边和结构折线。修前修后采用同一个 `--crease-angle`（默认 135 度）和采样设置。图上不连续的笔画先确认是否被邻件遮挡。检查总装位置时把遮挡件纳入渲染范围。需要前景蒙版时，用同一 `--reuse` 机位运行默认灰模模式，从透明通道取轮廓和真正透出背景的孔。

**给线段打分。** 在图纸原始像素网格上，沿外缘、孔沿和内部折线分别描出可辨的区间。遇到拼装箭头、编号、遮挡或裁断就分段。把有效区域限定到同一特征，避免附近另一条线误配。以下为 `rim.json` 示例，左上像素中心为 `[0,0]`，`roi` 是可选的 `[左,上,宽,高]`，应给两版的可能偏移留出余量。

```json
{"image_size":[640,480],"traces":[
  {"id":"rim-upper","reference":[[180,168],[190,162],[202,160]],"roi":[168,148,50,36]}
]}
```

```text
python "SKILL_DIR/scripts/compare_drawn_edges.py" rim.json check/before/camera-01-lines.png --out check/before/rim.json
python "SKILL_DIR/scripts/compare_drawn_edges.py" rim.json check/after/camera-01-lines.png --out check/after/rim.json --overlay check/after/rim.png
```

工具用 NumPy、Pillow、SciPy，沿图纸描线按弧长取样，从距离变换读取到最近墨迹像素的距离。对透明灰模用 `--edge-source alpha`。输出每段的均值、P90 和采样最大值，以原图像素计。超采样渲染须先按原裁框缩回原图网格，两版使用相同的线宽、抗锯齿和取墨阈值。小于笔宽或配准误差的差异要结合叠图解释。

叠图中，橙色是图纸描线，蓝色是模型候选边，深色是重合像素。单向距离只衡量已描的区间，多画的模型边仍会在叠图里显蓝。区域内完全没有候选边时，工具返回 `no_candidate_edge`。若两边都可描出对应线段，用双向折线距离复核。若有完整封闭的前景，再比较蒙版 IoU。[单向像素距离](../scripts/compare_drawn_edges.py) · [双向折线距离](detail-evidence.md) · [蒙版比较](inspection.md)

## 弧面有条带时，先做同一网格的对照

保留出现条带的原始版本和预览。用同一机位、窄条形灯、中性材质和曝光拍两张。`*-native.png` 使用求值后的原有面与法线，`*-flat.png` 在临时网格上逐面着色。用同一命令对修后工程复拍，固定采样数。模型源文件可直接复用。

```text
blender -b before.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Housing --reuse check/before/cameras.json --mode normals --samples 32 --out check/before-surface
blender -b after.blend --python-exit-code 1 -P "SKILL_DIR/scripts/render_clay.py" -- --root Housing --reuse check/before/cameras.json --mode normals --samples 32 --out check/after-surface
```

|同机位观察|下一步|
|---|---|
|逐面图重现预览的环带，原生法线图上的高光连续|检查生成该张预览时是否按三角形赋单色。若问题出现在网页，核对导出文件的角点法线、硬边拆点、实时材质的平面着色设置，并在成品页面回看。|
|两张图的剪影在同一位置折断，或穿过条带的截面能量到突兀的转角|找出采样过稀的方向。对回转壳可分别量周向与沿母线的转角，再调整母线或加密相应区间。用斜视复查外缘和高光。|
|剪影连续，原生图仍在网格接缝处断光|查看接缝两侧是否共点、角点法线是否连续，以及是否有重面。保留孔唇、折边和真实分件缝处有依据的硬边。|

确认时同时看修前原生图、修后原生图和用户实际看到的那种预览。一处表面可以同时有采样太稀和预览逐面着色两个原因。
