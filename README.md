# Project 2 分类器可视化

SZU《Python 程序设计》课程 Project 2。这次作业主要做一件事：把训练好的分类器画出来，让人能看懂它。哪片区域会被判成什么花，判的时候有多大把握，三维空间里的决策边界在哪里，训练时这些区域怎么一步步成形。这些都要变成图。

仓库里所有图都用 Matplotlib 画。模型都是 [main.py](main.py) 先训练好的，绘图函数拿到模型之后只画图，不重新训练。

> 说明：README 和代码注释用中文，图里的坐标轴、标题、图例用英文。Matplotlib 默认字体 DejaVu Sans 没有中文字形，中文会渲染成方框（`Glyph 30340 missing from font(s)`），所以图上统一用英文。

作业要求"不要改 main.py、不要改函数签名"，两条都遵守了。下面表里标"作业"的是必须完成的四个函数，标"额外"的是 Task #4 的自选扩展。

## 一、main.py 里定好的流程

特征、划分、标准化这些参数都是 main.py 写死的，绘图函数只是拿到结果：

| 项目 | 取值 |
|---|---|
| 二维特征（Task #1） | x3 花瓣长度 (cm)、x4 花瓣宽度 (cm)，即 iris.data[:, 2:4] |
| 三维特征（Task #2 / #3） | x2 萼片宽度、x3 花瓣长度、x4 花瓣宽度，原始 cm |
| 数据划分 | train_test_split(test_size=.3, stratify=y, random_state=42)，105 朵训练，45 朵验证 |
| 标准化 | StandardScaler 只在 105 朵训练花上 fit |
| 二维探针网格 | meshgrid(linspace(.6, 7.3, 160), linspace(-.1, 2.8, 120))，共 19200 个位置 |
| 三维探针 | 11 × 15 × 11 = 1815 个位置，取 x2、x3、x4 的实测范围 |

训练出来的模型有三个。Task #1 用两个：LogisticRegression(max_iter=500) 和 RandomForestClassifier(n_estimators=100, random_state=42)，都在 105 朵标准化花瓣上做三分类。Task #2 / #3 共用一个 LogisticRegression(max_iter=1000)，训练数据是 mask = y > 0 挑出的 100 朵 versicolor / virginica，用原始 cm，二分类，所以它的 classes_ 是 [1, 2]。

## 二、作业的四个函数

**plot_regions(ax, xx, yy, region, X, y)**

先画背景，再画花。19200 个位置上的预测类别用 contourf 铺成三条柔和色带，150 朵真实的花按真实类别用饱和色点画在上面。花点颜色和脚下底色不一样的地方，就是分错的花。这张图顺便就是一张误差图。

**plot_probabilities(axes, xx, yy, probabilities, class_names)**

每个物种一个面板，画 probabilities[..., k]，k = 0、1、2。三个面板共用同一套 linspace(0, 1, 11) 的色阶，各自带一个 0–1 的 colorbar，所以可以直接互相比较：virginica 面板最暗的地方，正是 setosa 面板最亮的地方。色图全仓库统一用 viridis_r，亮 = 概率低。

**plot_boundary_3d(ax, model, X, y)**

三维任务的模型在原始 cm 上训练，分数是 w2·x2 + w3·x3 + w4·x4 + b，q = 0.5 的地方对应分数为 0 的平面。把高度解出来就是 x4 = -(w2·x2 + w3·x3 + b) / w4。

画平面时 x3 只取 4.3 到 5.4 cm。如果铺满整个花瓣长度范围，x4 会算到 −0.9 到 +4.1，而坐标盒的 z 轴只有 0.8 到 2.6。Matplotlib 在 3D 里不会把出界的曲面裁掉，图会被撑坏，所以窗口要收窄。

**plot_probability_3d(ax, model, X, y)**

在三维体积里撒 1815 个探针，颜色取 model.predict_proba(probes)[:, 1]，也就是 P(virginica)。色标固定 vmin=0、vmax=1。

## 三、Task #4 扩展

Task-4.pdf 里这题标了 optional，两个选项我都做了。

**学习过程回放（task4_learning_replay.py）**

data/learning_states.npz 存了 301 个模型快照，每个 epoch 一个。weights[e] 的形状是 (2, 3)，biases[e] 是 (3,)。这些状态作用在标准化后的花瓣上，所以探针要先过同一个 scaler：

```python
scores  = (probe - scaler.mean_) / scaler.scale_ @ W + b
classes = scores.argmax(axis=1).reshape(shape)
```

没有重新训练任何模型。花的位置一帧都不动，动的只有参数 θ = (W, b)。这个脚本输出三样东西：learning_snapshots.png（epoch 0、15、300 的三联图）、accuracy.png（训练和验证准确率曲线）、learning.gif（61 帧动画，左边区域演化，右边准确率曲线上跟着游标）。

回放里能看出区域最后收敛成沿花瓣长度排开的蓝、橙、绿三条平行带，epoch 0 时几乎看不出结构，epoch 15 已经有三条色带的雏形。每一帧的准确率和 learning_history.csv 对得上：epoch 0 = 12/45，epoch 15 = 31/45，epoch 300 = 41/45，也就是 26.7%、68.9%、91.1%。训练集最后 97.1%，比验证集高 6 个百分点，300 个 epoch 也没有过拟合。

**决策平面加概率（task4_boundary_probes.py）**

把 Task #2 的 q = 0.5 平面和 Task #3 的 1815 个探针画在同一张图里，探针按各自的 q 上色，输出 boundary_probes.png。落在平面上的点 q 应该正好是 0.5，颜色要跨过曲面翻转。实测 |q − 0.5| < 0.01 的探针有 12 个，它们到所画平面的垂直距离最大 0.010 cm。logistic 模型里 q = sigmoid(w·x + b)，所以 q = 0.5 和 w·x + b = 0 是一回事。

## 四、怎么跑

```bash
pip install -r requirements.txt

python main.py --completed        # 作业的六张核心图
python task4_learning_replay.py   # 三联图 + 准确率曲线 + learning.gif
python task4_boundary_probes.py   # 决策平面 + 概率探针
```

--completed 是作业自带的自检开关。只要还留着 NotImplementedError，main.py 就以退出码 1 结束，所以 EXIT=0 表示四个函数都写完了。

## 五、结果

| 任务 | 模型 | 验证集准确率 |
|---|---|---|
| Task #1（二维，三分类） | LogisticRegression(max_iter=500) | 91.1%（41/45） |
| Task #1（二维，三分类） | RandomForestClassifier(n_estimators=100) | 95.6%（43/45） |
| Task #2 / #3（三维，二分类） | LogisticRegression(max_iter=1000) | 训练集 97.0%（97/100） |
| Task #4 回放第 300 帧 | 保存的快照 | 训练 97.1%，验证 91.1%（41/45） |

随机森林多对 2 朵花，边界是台阶状的，概率图也更碎。报告里会把这两张图放在一起对比。

## 六、图和输出的清单

全部在 outputs/ 下。

| 文件 | 来源 | 说明 |
|---|---|---|
| logistic_regions.png、forest_regions.png | 作业 | 预测区域 + 真实花点 |
| logistic_probabilities.png、forest_probabilities.png | 作业 | 每个物种一个概率面板 |
| boundary_3d.png | 作业 | q = 0.5 的决策平面 |
| probability_3d.png | 作业 | 按 P(virginica) 着色的探针体积 |
| learning_snapshots.png | 额外 | 回放的三联图 |
| learning.gif | 额外 | 回放动画 |
| accuracy.png | 额外 | 训练 / 验证准确率曲线 |
| boundary_probes.png | 额外 | 决策平面 + 概率探针 |

## 七、目录结构

```text
main.py                       作业提供，没改过
tasks.py                      作业的四个函数 + 额外的 draw_frame
task4_learning_replay.py      额外，回放 301 个模型快照
task4_boundary_probes.py      额外，决策平面 + 概率探针
requirements.txt              作业提供
data/                         作业提供的模型快照和准确率历史
task-sources/                 四份任务书 PDF
outputs/                      全部成品图
README.md、ASSIGNMENT.md      为提交自己写的说明文档（ASSIGNMENT.md 是任务书的英文整理）
```

## 八、类图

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

main.py 负责训练，tasks.py 只负责画，所以每个绘图函数的第一个参数都是 ax / axes，函数内部不建图。同一个函数因此能塞进 1×3 面板、单个 3D 坐标轴，或者动画的一帧里。

## 九、数据来源和改动

data/ 和 task-sources/ 里的东西都是作业原样提供的。main.py、requirements.txt 没动。四个函数的签名没动。outputs/ 里的图都可以用第四节的命令重新生成。自己新加的文件是 tasks.py 里的 draw_frame 和配色常量、两个 task4 脚本、README.md、ASSIGNMENT.md。

66LzC66
