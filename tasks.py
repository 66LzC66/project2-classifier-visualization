"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

# 课堂 probe_grid_figures.py 里的配色常量
INK = "#172A30"
COLORS = ["#1D67C8", "#C26010", "#007B58"] # 三个类别的点颜色
PASTEL = ListedColormap(["#CBDFFF", "#FFE2C7", "#C6E5DC"]) # 三个类别的区域颜色
NAMES = ["setosa", "versicolor", "virginica"] #山鸢尾，变色鸢尾，维吉尼亚鸢尾
XLIM, YLIM = (0.6, 7.3), (-0.1, 2.8) #根据花瓣数据的实际最小/最大值再加一点点得来，是x,y轴显示的范围
A = np.array([5.0, 1.2])

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    """用contourf把分类器对整个平面每个点的硬(没有用到probabilities)分类结果（0/1/2）涂成三块浅色背景，即“决策区域”
    一个画布ax，xx,yy(120,160)是表格坐标，region(120,160)是预测的物种ID，X(150,2)是150朵花，花瓣长短和花瓣宽窄,y(150,)是花的物种，共三种，见NAMES"""
    #根据levels分配颜色集PASTEL给各个物种ID也就是 0 1 2 分颜色
    ax.contourf(xx, yy, region, levels=[-.5, .5, 1.5, 2.5], cmap=PASTEL)
    
    for class_id in range(3):
        mask = y == class_id #挑出属于这个类别的所有花(50朵)
        ax.scatter(X[mask, 0], X[mask, 1], s=22, color=COLORS[class_id], #添加这种类别的花的散点图，用颜色集COLORS
            label=NAMES[class_id], edgecolors="white", linewidths=.5) #最后两个参数是点的描边颜色和描边宽度
    
    ax.set(xlim=XLIM, ylim=YLIM, xticks=[1, 3, 5, 7], yticks=[0.2, 1.2, 2.2], #_ticks是刻度位置
       xlabel=r"$x_3$  petal length (cm)", ylabel=r"$x_4$  petal width (cm)")
    ax.legend(loc="upper left", ncol=3, fontsize=10, frameon=False) #给出图例，左上角，三列，字号为10，无边框和背景


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    """把"模型对每个类别在每个位置的概率"拆成三张并排热力图，用来展示分类器的置信度分布
    与 TODO-A 的硬分类背景互补，TODO-A 看"判成谁"，TODO-B 看"有多确定"
    axes是3个独立的画布，probabilities(120, 160, 3)是每个网格点上三类各自的概率，最后一维是类别，class_names跟NAMES相同"""
    levels = np.linspace(0, 1, 11) #从0到1均匀取11个点，步长0.1，会有10个颜色带；三个面板共用的0~1色阶
    for ax, k, name in zip(axes, range(3), class_names):
        layer = probabilities[..., k] #取出第 k 个类别的概率层
        image = ax.contourf(xx, yy, layer, levels=levels, cmap="viridis_r") #把layer画成连续渐变的填充热力图,viridis是色图
        #当前面板 ax 的旁边挂一条竖直色条，告诉读者"这张热力图里哪种颜色对应哪个概率值"
        ax.figure.colorbar(image, ax=ax, label=f"P({name})", #ax是figure上的一个子图，ax.figure就是包含它的那张大画布
                   ticks=[0, .25, .5, .75, 1]) 
        ax.set(title=name, xlim=XLIM, ylim=YLIM, xticks=[1, 3, 5, 7], yticks=[0.2, 1.2, 2.2],
               xlabel=r"$x_3$  petal length (cm)", ylabel=r"$x_4$  petal width (cm)")
    


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    """画出 3D 空间里画出决策平面分类versicolor、virginica两种花
    已经训练好的对象model里面有(权重 w2,w3,w4 和截距 b)
    #X(100, 3)现在是100朵，3个特征 萼片宽 花瓣长 花瓣宽，y(100,)现在只含两种类别versicolor、virginica"""
    w2, w3, w4 = model.coef_[0] # 三个特征的权重
    b = model.intercept_[0] # 截距
    x2_grid, x3_grid = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 24), #x2_grid,x3_grid,x4_grid都是(24,24)
    np.linspace(4.3, 5.4, 24),) # 造一个 x2-x3 平面网格，x3坐标轴只取x4落在zlim内的那一段，x4过大会导致平面向上顶穿了坐标盒
    #sigmoid(s) = 1 / (1 + e^(-s)) 题目说分类阈值是0.5，也就是sigmoid(s)=0.5，解得s(得分)=0 = w2·x2 + w3·x3 + w4·x4 + b
    x4_grid = -(w2*x2_grid + w3*x3_grid + b) / w4   # 用公式算出对应高度
    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="#759a9e",  #决策平面，灰青色不抢散点视觉焦点，36%透明度能看到面和点
                    alpha=.36, edgecolor="#41585A", linewidth=.9) #深灰网格线，粗细0.9
    for label, color in ((1, "#C26010"), (2, "#007B58")):
        mask = y == label
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2],
               s=18, color=color, depthshade=False, #点的大小是18，关闭景深效果，也就是远处的点变暗的效果
               label=NAMES[label], edgecolors="white", linewidths=.4)
    ax.set(xlabel=r"$x_2$  sepal width (cm)",ylabel=r"$x_3$  petal length (cm)",zlabel=r"$x_4$  petal width (cm)",
               zlim=(0.8, 2.6),title="decision plane at $q=0.5$") #zlim防止某些值过大把 z 轴撑变形
    ax.view_init(elev=25, azim=140) #固定视角，仰角 25°，方位角 140°
    ax.legend(loc="upper left", fontsize=10) 

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    """在3D空间里画"概率体积"，让模型预测每个点是 virginica 的概率，用颜色（viridis_r）把概率画成"彩色点云" model,X,y和TODO-C相同；"""
    x2v = np.linspace(X[:,0].min(), X[:,0].max(), 11) # x2 取 11 点
    x3v = np.linspace(X[:,1].min(), X[:,1].max(), 15) # x3 取 15 点
    x4v = np.linspace(X[:,2].min(), X[:,2].max(), 11) # x4 取 11 点
    #以三个特征为轴建造三维空间网络，g2 g3 g4都是(11, 15, 11); "ij" 让"第 k 个数组沿第 k 维变"
    g2, g3, g4 = np.meshgrid(x2v, x3v, x4v, indexing="ij") #格点(i,j,k)的坐标就是(g2(i,j,k),g3(i,j,k),g4(i,j,k))
    #把三维网格"压扁"成(11*15*11=1815, 3)的探针表 g2.ravel()是按行优先把三维数组拍成1815的一维，np.column_stack再三列拼成矩阵
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()]) #eg.probes第3行(2,5,7)=格点(0,1,1)的坐标/特征值是(2,5,7)
    #让模型对1815个格点逐个预测"属于两类的概率"，然后只取第1列（virginica 的概率）
    q = model.predict_proba(probes)[:, 1]  
    points = ax.scatter(*probes.T, c=q, cmap="viridis_r", vmin=0, vmax=1, s=8, depthshade=False, alpha=.8) #颜色c依据概率
    ax.figure.colorbar(points, ax=ax, label=r"$q=P(\mathrm{virginica})$",
                   shrink=.6, pad=.10, #色条长60%，与axes间距10%
                   ticks=[0, .25, .5, .75, 1])
    ax.set(xlabel=r"$x_2$  sepal width (cm)",
       ylabel=r"$x_3$  petal length (cm)",
       zlabel=r"$x_4$  petal width (cm)",
       title="virginica on a 3D grid")
    ax.view_init(elev=25, azim=140)
    

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, scaler=None):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    """用一组"已经训练好、保存下来的"(W, b) 在固定的网格上重画决策区域，全程不重新训练任何模型。
    这是给扩展任务用的可选钩子：把 epoch 0/15/300... 的状态依次喂进来，就能看到边界怎么移动。

    ax      一块画布
    state   (W, b) —— W(2,3) 是第 epoch 个状态的权重，b(3,) 是截距，来自 data/learning_states.npz
    grid    (xx, yy) —— 与 main.py 完全相同的探针网格，两者都是 (120,160) 的厘米坐标
    shape   xx.shape，即 (120,160)；把一维预测结果 reshape 回网格形状要用它
    X,y     150 朵花的花瓣长/宽（厘米）与物种 0/1/2，只用来画散点当背景参考
    scaler  拟合在训练集上的 StandardScaler；这些保存的状态是在"标准化后"的花瓣数据上训练出来的，
            所以喂给 W 之前必须先标准化。不传时退化为用 X 自己的均值/标准差标准化。
    """
    W, b = state                       # (2,3)、(3,)
    xx, yy = grid                      # (120,160)、(120,160)
    if scaler is None:                 # 没有传入 scaler 就用这批花自己的统计量近似
        mean, scale = X.mean(axis=0), X.std(axis=0)
    else:                              # StandardScaler 学到的正是 mean_ 和 scale_(也就是标准差)
        mean, scale = scaler.mean_, scaler.scale_

    # 把 (120,160) 的网格压成 (19200,2) 的探针表，每个点是一朵"虚拟花"的 (花瓣长, 花瓣宽)
    probe = np.column_stack([xx.ravel(), yy.ravel()])
    # 先标准化再乘权重加截距：得到 19200 个位置在三个类别上的得分，argmax 就是硬分类结果
    scores = (probe - mean) / scale @ W + b          # (19200,3)
    classes = scores.argmax(axis=1).reshape(shape)   # (120,160)，取值 0/1/2

    # 用与 TODO-A 相同的三块浅色画决策区域，让它和核心图看起来是一套图
    ax.contourf(xx, yy, classes, levels=[-.5, .5, 1.5, 2.5], cmap=PASTEL, alpha=.85)
    for class_id in range(3):                        # 花朵位置自始至终不动，动的是边界
        mask = y == class_id
        ax.scatter(X[mask, 0], X[mask, 1], s=16, color=COLORS[class_id],
                   label=NAMES[class_id], edgecolors="white", linewidths=.4)
    ax.set(xlim=XLIM, ylim=YLIM, xticks=[1, 3, 5, 7], yticks=[.2, 1.2, 2.2],
           xlabel=r"$x_3$  petal length (cm)", ylabel=r"$x_4$  petal width (cm)")
    return classes                                   # 返回预测结果，方便调用方顺手算准确率
