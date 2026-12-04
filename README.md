# Project 2 —— 分类器可视化

SZU《Python 程序设计》课程 Project 2。这份作业的目标不是训练一个更准的分类器，而是**把一个已经训练好的分类器"画"给人看**：它认为哪片区域是什么花、它有多确定、它在三维空间里的决策边界长什么样，以及它在训练过程中怎么一步步变好的。

本仓库里的每一张图都由 Matplotlib 依据 [main.py](main.py) 给定的流程生成。绘图函数接收的是已经训练好的模型，只负责画，不重新训练。

> **说明**：README 和代码注释用中文，但**图里的坐标轴、标题、图例是英文**。原因是 Matplotlib 默认字体 DejaVu Sans 不含中文字形，中文会渲染成方框（`Glyph 30340 (\N{CJK UNIFIED IDEOGRAPH-7684}) missing from font(s) DejaVu Sans`），所以图上一律用英文标注。

---

## 一、先分清：哪些是作业，哪些是额外写的

| 标记 | 内容 | 来源 |
|---|---|---|
| **【提供】** | `main.py`、`requirements.txt`、`data/`、`task-sources/` | 老师随作业发放，**未做任何修改** |
| **【作业】** | `tasks.py` 里 4 个绘图函数 → `outputs/` 里 6 张核心图 | `task-sources/Task-1~3.pdf` 的硬性要求 |
| **【额外】** | `tasks.py` 的 `draw_frame` + `task4_learning_replay.py` + `task4_boundary_probes.py` → 另外 4 个输出 | `task-sources/Task-4.pdf` 标注为 **optional**，自选扩展，不是必须做的 |
| **【额外·文档】** | `README.md`、`ASSIGNMENT.md` | 为了这次提交我自己写的，不属于作业要求 |

**一句话版本**

- 只算**作业**的：`tasks.py` 的 `plot_regions`、`plot_probabilities`、`plot_boundary_3d`、`plot_probability_3d` 四个函数，以及它们生成的 6 张图。
- **额外**做的：Task #4 的两个扩展（学习过程回放、决策平面 + 概率探针），共 4 个输出文件。
- `main.py`、`requirements.txt`、`data/`、`task-sources/` 全部保持原样；作业要求"不要改 main.py、不要改函数签名"，这一点严格遵守。

---

## 二、【作业】给定的分析流程

`main.py` 已经定好了所有参数，绘图函数只是消费它的产物：

| 项目 | 取值 |
|---|---|
| 二维特征（Task #1） | `x3` 花瓣长度 (cm)、`x4` 花瓣宽度 (cm)，即 `iris.data[:, 2:4]` |
| 三维特征（Task #2 / #3） | `x2` 萼片宽度、`x3` 花瓣长度、`x4` 花瓣宽度（**原始 cm，未标准化**） |
| 数据划分 | `train_test_split(test_size=.3, stratify=y, random_state=42)` → 105 训练 / 45 验证 |
| 标准化 | `StandardScaler` **只在 105 朵训练花上** fit |
| 探针网格 | `meshgrid(linspace(.6, 7.3, 160), linspace(-.1, 2.8, 120))` = 19 200 个位置 |
| 三维探针 | 11 × 15 × 11 = 1815 个位置，覆盖 `x2`/`x3`/`x4` 的实测范围 |

三个分类器：

| 任务 | 模型 | 训练数据 |
|---|---|---|
| Task #1 | `LogisticRegression(max_iter=500)` | 105 朵标准化后的花瓣数据，三分类 |
| Task #1 | `RandomForestClassifier(n_estimators=100, random_state=42)` | 同上 |
| Task #2 / #3 | `LogisticRegression(max_iter=1000)` | `mask = y > 0` 的 100 朵 versicolor / virginica，原始 cm，二分类 |

---

## 三、【作业】四个函数做了什么

**Task #1 `plot_regions(ax, xx, yy, region, X, y)`**
用 `contourf` 把 19 200 个位置上的**预测类别**铺成三块柔和色带（`ListedColormap` 三种粉彩色），再把真实的 150 朵花按真实类别用三种饱和色点叠在上面。这样一来，**一朵花的颜色和它脚下的底色不一致，这朵花就是被分错的**——这张图同时是一张误差图。

**Task #1 `plot_probabilities(axes, xx, yy, probabilities, class_names)`**
每个物种一个面板，画 `probabilities[..., k]`。三个面板共用同一套 `np.linspace(0, 1, 11)` 色阶、每格独立的 0–1 colorbar，**只有这样三个面板才能互相对比**：virginica 面板最暗的地方，正是 setosa 面板最亮的地方。全仓库统一用 `viridis_r`，让"亮 = 概率低"在二维和三维里含义一致。

**Task #2 `plot_boundary_3d(ax, model, X, y)`**
给出的二分类模型是在原始 cm 上训练的，所以边界就是 `w2·x2 + w3·x3 + w4·x4 + b = 0`，即 `q = sigmoid(score) = 0.5` 的那张平面。解出高度：`x4 = -(w2·x2 + w3·x3 + b) / w4`。
平面的 `x3` 窗口故意收窄到 4.3–5.4 cm：如果铺满整个花瓣长度范围，算出来的 `x4` 会跑到 −0.9 ~ +4.1 cm，远超 0.8–2.6 cm 的坐标盒，而 Matplotlib 在 3D 里**不会把出界的曲面裁掉**，图会被撑坏。

**Task #3 `plot_probability_3d(ax, model, X, y)`**
在 11 × 15 × 11 的体积里撒 1815 个探针，每个点按 `model.predict_proba(probes)[:, 1]` 着色，色标固定 `vmin=0, vmax=1`。这个二分类模型的 `classes_ == [1, 2]`，所以第 1 列（从 0 数）就是 P(virginica)。

---

## 四、【额外】Task #4 扩展：两个可选题目都做了

`task-sources/Task-4.pdf` 里给了两个选项，两个都实现了。

### A. 学习过程回放（不重新训练任何模型）

`data/learning_states.npz` 存着 301 个模型快照（每个 epoch 一个）：`weights[e]` 形状 (2, 3)，`biases[e]` 形状 (3,)。这些状态作用在**标准化后**的花瓣数据上，所以探针网格必须先过同一个 scaler：

```python
scores  = (probe - scaler.mean_) / scaler.scale_ @ W + b
classes = scores.argmax(axis=1).reshape(shape)
```

因为什么都不重新训练，**花的位置一帧都不动，动的只有参数 θ = (W, b)**。`task4_learning_replay.py` 输出：

| 文件 | 内容 |
|---|---|
| `learning_snapshots.png` | epoch 0 / 15 / 300 三联图，同一块画布。"花不动，只有边界在动" |
| `accuracy.png` | 训练 / 验证准确率曲线，标出三个关键时刻 |
| `learning.gif` | 61 帧动画：左边区域演化，右边同步跟着准确率曲线游标走 |

它让下面三件事变得可见：

1. **区域最后收敛成一套顺序**：epoch 0 几乎随便切，epoch 15 已经出现三条色带，epoch 300 收敛成沿花瓣长度排列的蓝→橙→绿三条平行带——分类器最终去模仿真正能分开物种的那个特征。
2. **每一帧的准确率是可核对的**：epoch 0 = 12/45、epoch 15 = 31/45、epoch 300 = 41/45，与 `learning_history.csv` 的 26.7 % / 68.9 % / 91.1 % 完全一致。
3. **过拟合不明显**：训练 97.1 % 对验证 91.1 %，只差 6 个百分点——这么简单的线性模型，在花瓣数据上跑 300 个 epoch 也压不出大差距。

### B. 决策平面与概率放在同一张图里

`task4_boundary_probes.py` 保留 Task #2 的 `q = 0.5` 平面，同时把 Task #3 的 1815 个探针按各自的 `q` 上色（输出 `boundary_probes.png`，左右两联）。摆在平面上的探针必须**恰好**是 `q = 0.5`，所以颜色必须跨过这个曲面翻转——实测确实如此：`|q − 0.5| < 0.01` 的 12 个探针，到所画平面的垂直距离最大只有 **0.010 cm**（因为 logistic 模型 `q = sigmoid(w·x + b)`，`q = 0.5` 等价于 `w·x + b = 0`）。

---

## 五、怎么跑

```bash
pip install -r requirements.txt

python main.py --completed        # 【作业】六张核心图
python task4_learning_replay.py   # 【额外】三联图 + 准确率曲线 + learning.gif
python task4_boundary_probes.py   # 【额外】决策平面 + 概率探针
```

`--completed` 是作业自带的自检开关：只要还留着 `NotImplementedError`，`main.py` 就以退出码 1 结束。所以 `EXIT=0` 就等于"四个绘图任务全部写完了"。

---

## 六、结果

| 任务 | 模型 | 验证集准确率 |
|---|---|---|
| 【作业】Task #1（二维，三分类） | `LogisticRegression(max_iter=500)` | **91.1 %**（41/45） |
| 【作业】Task #1（二维，三分类） | `RandomForestClassifier(n_estimators=100)` | **95.6 %**（43/45） |
| 【作业】Task #2 / #3（三维，二分类） | `LogisticRegression(max_iter=1000)` | 一张平面即可分开 versicolor / virginica |
| 【额外】Task #4 回放 | 第 300 个快照 | 训练 97.1 % / 验证 91.1 %（41/45） |

随机森林多对了 2 朵花，代价是它的边界是台阶状的、概率分布也更碎——这个对比正是报告里要讨论的部分。

---

## 七、图与输出的清单

全部在 [`outputs/`](outputs/) 下。

| 文件 | 标记 | 它回答的问题 |
|---|---|---|
| `logistic_regions.png`、`forest_regions.png` | 【作业】 | 每个位置被预测成什么花？哪些花被分错了？ |
| `logistic_probabilities.png`、`forest_probabilities.png` | 【作业】 | 每个物种的把握有多大？三个面板能直接对比吗？ |
| `boundary_3d.png` | 【作业】 | 三维里从 versicolor 切到 virginica 的那张面在哪？ |
| `probability_3d.png` | 【作业】 | 这份把握在空间里长成什么体积？ |
| `learning_snapshots.png` | 【额外】 | 训练过程中预测区域怎么移动？ |
| `learning.gif` | 【额外】 | 同一件事的动画版，旁边配准确率曲线 |
| `accuracy.png` | 【额外】 | 训练/验证差距是从哪一段拉开的？ |
| `boundary_probes.png` | 【额外】 | 哪些位置正好落在决策平面上（模型拿不定主意的地方）？ |

---

## 八、目录结构

```
main.py                        【提供】给定的分析流程，未改动
tasks.py                       【作业】四个绘图函数 + 【额外】Task#4 的 draw_frame
task4_learning_replay.py       【额外】回放 301 个模型快照
task4_boundary_probes.py       【额外】决策平面 + 概率探针
requirements.txt               【提供】numpy、matplotlib、scikit-learn、Pillow
data/                          【提供】保存的模型快照与准确率历史
task-sources/                  【提供】四份任务书 PDF
outputs/                       全部成品图（6 张作业 + 4 个额外）
README.md                      【额外·文档】本文件
ASSIGNMENT.md                  【额外·文档】四份任务书整理成的可读文字（保留英文原文措辞）
```

---

## 九、类图

```mermaid
classDiagram

    class IrisFlowers {
        +X : 150 by 2 array, petal length and width in cm
        +y : 150 labels, setosa 0 versicolor 1 virginica 2
    }

    class FittedClassifier {
        +classes_ : array of the trained labels
        +coef_ : array of weights
        +intercept_ : array of bias
        +predict_proba(X) ndarray
    }

    class SavedStates {
        +weights : 301 by 2 by 3 array, one state per epoch
        +biases : 301 by 3 array
        +history : 301 epochs of train and validation accuracy
    }

    class main {
        <<driver>>
        +build_split()
        +fit_two_classifiers()
        +fit_binary_model()
        +save(name, draw, kind)
    }

    class tasks {
        <<plotting module>>
        +palette : INK COLORS PASTEL NAMES XLIM YLIM
        +plot_regions(ax, xx, yy, region, X, y) None
        +plot_probabilities(axes, xx, yy, probabilities, class_names) None
        +plot_boundary_3d(ax, model, X, y) None
        +plot_probability_3d(ax, model, X, y) None
        +draw_frame(ax, state, grid, shape, X, y, scaler) ndarray
    }

    class task4_learning_replay {
        <<Task 4 extension>>
        +build_inputs()
        +correctness(state, scaler, X, y, index) int
        +main()
    }

    class task4_boundary_probes {
        <<Task 4 extension>>
        +build_model()
        +plane_mesh(model) ndarray
        +probe_grid(X3) ndarray
        +main()
    }

    main ..> IrisFlowers : loads
    main ..> FittedClassifier : fits
    main ..> tasks : hands over axes and model
    tasks ..> IrisFlowers : scatters
    task4_learning_replay ..> SavedStates : replays
    task4_learning_replay ..> tasks : reuses draw_frame
    task4_boundary_probes ..> FittedClassifier : fits its own binary model
    task4_boundary_probes ..> IrisFlowers : probes the same space
```

这里要特别注意的分工：**`main.py` 负责训练，`tasks.py` 只负责画**。所以每个绘图函数的第一个参数都是 `ax` / `axes`，函数内部不建图——同一个函数因此能塞进 1×3 面板、单个 3D 坐标轴，或者动画的一帧里。

---

## 十、数据来源与改动边界

- `data/learning_states.npz`、`data/learning_history.csv`、`task-sources/` 下的四份 PDF 都是作业原样提供，未做任何修改。
- `main.py`、`requirements.txt` 未修改；四个绘图函数的签名未修改。
- `outputs/` 里的图全部可以用第五节的三条命令重新生成。
- 除 `tasks.py` 的四个作业函数之外，**额外新增**的只有：`tasks.py` 里的 `draw_frame` 与配色常量、两个 `task4_*.py` 脚本、`README.md`、`ASSIGNMENT.md`。

---

**66LzC66** —— 代码实现、全部图，以及 Task #4 的两个扩展。
