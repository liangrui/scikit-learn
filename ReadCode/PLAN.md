# scikit-learn 代码深度解析 —— 写作计划

> 本计划旨在用 **三篇长文** 对 scikit-learn 项目进行系统性、多维度的深度解析，输出到 `ReadCode/` 目录。采用「总—分—总」写作风格，每篇配图配 mermaid 流程图，附使用指南与实战案例，并对所有 mermaid 语法做严格校验。

---

## 一、项目速览（已完成的调研结论）

- **项目定位**：scikit-learn 是构建在 NumPy/SciPy 之上的经典机器学习库，2007 年由 David Cournapeau 发起，现为 Python 科学计算生态的支柱之一，BSD-3 开源协议。
- **代码规模**：`sklearn/` 顶级模块 30+，核心算法实现含大量 Cython（`.pyx`/`.pyx.tp`）扩展；构建系统为 Meson + meson-python。
- **核心抽象**：以 `BaseEstimator` 为根的「Estimator 契约」——`fit / predict / transform / score`，配合 `get_params/set_params/clone` 与 `<name>__<param>` 嵌套命名空间。
- **关键算法**：线性模型（Lasso/ElasticNet 坐标下降、SGD）、SVM（libsvm/liblinear）、决策树（CART）、集成（RandomForest/ExtraTrees/GradientBoosting/HistGB）、聚类（K-Means Lloyd/Elkan）、流形学习（t-SNE Barnes-Hut）、降维（PCA 多求解器）、近邻（KD-Tree/Ball-Tree）。
- **性能工程**：三层并行（joblib / OpenMP / BLAS）、Array API 跨后端（CuPy/PyTorch）、参数验证系统、元数据路由（SLEP006）、回调系统。

---

## 二、三篇文档总览

| 序号 | 文件名 | 主题维度 | 篇幅 |
|------|--------|----------|------|
| 第 1 篇 | `01_项目全景_架构与设计哲学.md` | 维度1：定位 / 代码结构 / 设计理念 / 原理 / 实现细节 / 整体流程 | 长篇 |
| 第 2 篇 | `02_算法原理_从数学到实现.md` | 维度2：算法模型 / 论文溯源 / 原理 + 例子 | 长篇 |
| 第 3 篇 | `03_深度思考_框架哲学与启示.md` | 维度3：框架哲学 / 算法框架思考 / 令人难忘的洞察 | 长篇 |

---

## 三、第 1 篇详细大纲：项目全景——架构与设计哲学

**文件**：`ReadCode/01_项目全景_架构与设计哲学.md`

### 总（开篇综述）
1. 一句话定位 scikit-learn：经典机器学习的「Python 母语」
2. 历史脉络：2007 GSoC → Inria 接力 → 1.x 成熟期 → 当下生态中心
3. 本篇导览图（mermaid 思维导图）

### 分（专题深挖）

#### 1.1 生态定位：科学 Python 的「机器学习枢纽」
- 与 NumPy / SciPy / Pandas / joblib / threadpoolctl 的依赖关系（mermaid 依赖图）
- scikit-learn-contrib 生态：imbalanced-learn、hdbscan、category-encoders…
- 周边工具链：auto-sklearn、sktime、scikit-optimize、skorch、scikeras、sklearn-onnx、skops
- 工业落地：Intel Extension、ONNX、treelite、emlearn
- 配图：`scikit-learn 生态星图`（用文本生成的概念图，配说明）

#### 1.2 代码结构：模块分层与目录哲学
- 顶级目录树解读（`sklearn/` 30+ 子包）
- `__init__.py` 的「门面 + 惰性加载」双职责（PEP 562 `__getattr__`）
- 公有 API vs 私有实现：`_` 前缀约定、`__all__` 的角色
- 纯 Python 与 Cython 的共生：`.pyx` / `.pxd` / `.pyx.tp` 模板体系
- Meson 构建系统：依赖检查、OpenMP 探测、BLAS ILP64 配置、跨包 cimport 拓扑
- mermaid：模块依赖拓扑图（utils → metrics → cluster → ensemble 的编译顺序）

#### 1.3 设计理念：Estimator 契约 —— 一致性高于一切
- 四种核心对象：Estimator / Predictor / Transformer / Model
- `__init__` 铁律：只存参数、不做逻辑（为何？便于 clone / set_params）
- `fit` 契约：返回 self、`y=None` 兼容无监督、重 fit 覆盖旧状态
- 命名约定：`coef_`、`classes_`、`n_features_in_`、`feature_names_in_` 的下划线语义
- mermaid：Estimator 类继承层次（BaseEstimator + Mixin 多继承 DAG）

#### 1.4 实现细节：性能工程的「三层并行 + 跨后端」
- **joblib 层**：`sklearn.utils.parallel.Parallel` 包装、配置/警告过滤器跨进程序列化
- **OpenMP 层**：`_openmp_helpers.pyx` 条件编译（`#ifdef _OPENMP` + no-op stub）、`prange` + `nogil`
- **BLAS 层**：`_cython_blas.pxd` 薄封装、`floating` 融合类型、LP64/ILP64 自适应
- **Array API 层**：`get_namespace` / `device` / `move_to` / DLPack 协议、CuPy/PyTorch 后端
- **参数验证**：`_parameter_constraints` 声明式约束、`Interval/StrOptions/HasMethods`、`_fit_context` 一次性校验
- mermaid：三层并行架构图 + 数据流

#### 1.5 整体流程：从数据到模型的「Pipeline 全链路」
- `Pipeline` 串联 transform → predict 的执行流
- `FeatureUnion` 并行特征工程
- `GridSearchCV` / `RandomizedSearchCV` 的交叉验证 + 并行评估
- 元数据路由（SLEP006）：`sample_weight` / `groups` 如何穿透 meta-estimator
- 回调系统：`ProgressBar` / `ScoringMonitor` 如何嵌入 fit 生命周期
- mermaid：Pipeline.fit → 各 step.fit_transform → final.predict 时序图

### 总（收束）
- 「一致性、可组合、可扩展」三原则的统一回望
- 设计哲学一句话总结：**让机器学习像搭积木一样简单**
- 配图：scikit-learn 的「一致性金字塔」

### 使用指南与案例
- 安装：pip / conda / 源码 Meson 三种方式
- 5 分钟上手：iris 分类 + Pipeline + GridSearchCV 端到端代码
- 调试技巧：`check_estimator`、`config_context`、`set_config(transform_output="pandas")`

### 配图清单
1. 生态星图（概念图 + 说明）
2. 模块依赖拓扑（mermaid graph TD）
3. Estimator 类继承 DAG（mermaid classDiagram）
4. 三层并行架构（mermaid graph LR）
5. Pipeline 时序图（mermaid sequenceDiagram）
6. 一致性金字塔（概念图 + 说明）

---

## 四、第 2 篇详细大纲：算法原理——从数学到实现

**文件**：`ReadCode/02_算法原理_从数学到实现.md`

### 总（开篇综述）
1. scikit-learn 算法版图：监督 / 无监督 / 半监督 / 降维 / 模型选择 五大族
2. 算法选择思维导图（对应官方 ml_map.svg）
3. 本篇结构说明：每类算法 = 数学公式 + 论文溯源 + 实现技巧 + 代码示例

### 分（按算法族逐一深挖）

#### 2.1 线性模型：从解析解到随机梯度
- **Ordinary Least Squares**：`min ‖y - Xw‖²`，解析解 `w = (XᵀX)⁻¹Xᵀy`，SVD 稳定求解
- **Ridge 回归**：L2 正则 `min ‖y-Xw‖² + α‖w‖²`，闭式解 via Cholesky / `solve_triangular`
- **Lasso**：`min 1/(2n)‖y-Xw‖² + α‖w‖₁`，**坐标下降法**
  - 论文：Tibshirani 1996（Lasso 原始）；Friedman et al. 2007（Pathwise Coordinate Deserialization）
  - 实现：`enet_coordinate_descent` Cython 内核、**Gap-safe screening rules**（零变量预筛）、Fortran 列主序
  - 例子：糖尿病数据集 Lasso 稀疏路径
- **ElasticNet**：`min 1/(2n)‖y-Xw‖² + α·l1_ratio·‖w‖₁ + 0.5·α·(1-l1_ratio)·‖w‖²`
- **SGDClassifier/Regressor**：`min 1/n Σ loss(yᵢ, xᵢw) + penalty(w)`
  - 学习率调度：Bottou 的 `optimal` η = 1/(α(t+t0))
  - 论文：Crammer et al. 2006（Passive-Aggressive）；Zhang 2004（modified Huber）
  - 实现：`_plain_sgd` 模板化 Cython、`partial_fit` 在线学习、早停 + 验证集
  - 例子：MNIST 在线分类演示 `partial_fit`
- **Logistic Regression**：IRLS / SAG / SAGA / LBFGS 求解器对比
- mermaid：线性模型求解器决策树

#### 2.2 支持向量机：核技巧的对偶之美
- **硬间隔 SVM**：`min ½‖w‖² s.t. yᵢ(wᵀxᵢ+b) ≥ 1`
- **软间隔**：`min ½‖w‖² + CΣξᵢ`
- **核技巧**：`K(x,x') = ⟨φ(x), φ(x')⟩`，避免显式高维映射
  - RBF 核：`K(x,x') = exp(-γ‖x-x'‖²)`，γ='scale' 默认
  - 多项式核、sigmoid 核
- **对偶问题 + SMO**：libsvm 实现，`shrinking` 启发式缩减 active set
- **Platt scaling**：`P(y=1|x) = 1/(1+exp(af+b))`，论文 Platt 1999
- **LinearSVC**：liblinear 对偶坐标下降，`dual="auto"` 启发式
- 论文：Cortes & Vapnik 1995；Chang & Lin 2011（LIBSVM）；Fan et al. 2008（LIBLINEAR）
- 例子：iris 上 RBF-SVM 决策边界 + γ/C 调参可视化
- mermaid：SVM 求解器选择流程

#### 2.3 决策树与集成学习：从 CART 到梯度提升
- **CART 决策树**：贪心分裂最大化不纯度下降
  - Gini：`1 - Σpₖ²`；Entropy：`-Σpₖ log pₖ`；MSE：方差
  - 论文：Breiman, Friedman, Olshen, Stone 1984（《CART》书）
  - 实现：`_tree.pyx` 节点结构 96 字节、`DepthFirstTreeBuilder` 用 C++ stack 防爆栈、`BestSplitter` / `RandomSplitter`、Fenwick 树增量更新准则、缺失值路由
- **Random Forest**：Bootstrap 聚合 + 特征子采样
  - 论文：Breiman 2001（Random Forests）
  - 实现：`_parallel_build_trees` 并行、OOB 评估、`class_weight="balanced_subsample"`
  - 例子：手写数字 OOB 评估
- **Extra Trees**：极随机分裂阈值
  - 论文：Geurts, Ernst, Wehenkel 2006
- **Gradient Boosting（经典）**：`F_m = F_{m-1} + ν·h_m`，Friedman 算法 1 第 5 步线搜索
  - 论文：Friedman 2001（Greedy Function Approximation）；Friedman 1999（Stochastic GB）
- **HistGradientBoosting**：Newton boosting（二阶梯度 + Hessian）
  - 论文：Friedman 2001；Ke et al. 2017（LightGBM）
  - 实现：`BinMapper` 分位数分桶、`TreeGrower` 优先队列最佳优先生长、原生缺失值处理
  - 例子：Adult 收入分类 vs 经典 GB 速度对比
- mermaid：集成学习族谱

#### 2.4 聚类：从 Lloyd 到 Elkan 的加速之旅
- **K-Means（Lloyd）**：EM 迭代「分配 → 重心」，O(knT)
  - 论文：Lloyd 1982（原始）；Arthur & Vassilvitskii 2006（复杂度分析）
  - 实现：`lloyd_iter_chunked` 分块缓存友好
- **K-Means（Elkan）**：三角不等式加速
  - 论文：Elkan 2003（ICML）
  - 实现：`upper_bounds` / `lower_bounds` / `center_half_distances` / `distance_next_center` 四组界、增量更新
  - 例子：同数据集 Lloyd vs Elkan 迭代次数对比
- **k-means++ 初始化**：`n_local_trials = 2 + log(k)`
  - 论文：Arthur & Vassilvitskii 2007（SODA）
- **DBSCAN**：密度可达聚类
  - 论文：Ester, Kriegel, Sander, Xu 1996（KDD）
- **HDBSCAN**：层次密度聚类
- mermaid：聚类算法决策树

#### 2.5 降维与流形学习：从 SVD 到 t-SNE
- **PCA**：`X = USVᵀ`，主成分 = V 的行
  - 论文：Pearson 1901 / Hotelling 1933；Minka 2000（MLE 自动选维）；Halko, Martinsson, Tropp 2011（随机 SVD）
  - 5 种求解器：`full / arpack / randomized / covariance_eigh / auto`
  - 实现：`svd_flip` 符号确定性、Minka MLE 对数似然、whitening
  - 例子：iris PCA 2D 投影 + 解释方差比
- **t-SNE**：`min KL(P‖Q)`，Q 为 Student-t 重尾分布
  - 论文：van der Maaten & Hinton 2008（原始）；van der Maaten 2014（Barnes-Hut 加速）
  - 实现：Barnes-Hut 树 O(N log N) 梯度、early exaggeration、PCA 初始化
  - 例子：MNIST 降维可视化
- **Truncated SVD / NMF**：`min ‖X - WH‖`，非负矩阵分解
- mermaid：降维方法选择图

#### 2.6 近邻搜索：KD-Tree 与 Ball-Tree 的几何分治
- **KD-Tree**：轴对齐超矩形包围盒
  - 论文：Bentley 1975（原始）；Vanderplas 2013（sklearn 实现）
  - 实现：紧致边界（从真实数据扫描）、`node_bounds[2, ...]` 存上下界、隐式指针 `2i+1/2i+2`、`reduced distance`
- **Ball-Tree**：质心 + 半径
  - 论文：Omohundro 1989
  - 实现：质心边界、支持更多度量（Haversine、Mahalanobis…）
- **Brute Force**：何时退化为暴力搜索（小样本 / 高维度）
- 例子：iris 上 KD-Tree vs Ball-Tree vs Brute 查询性能对比
- mermaid：近邻算法选择流程

### 总（收束）
- 算法选择「 cheat sheet 」：一张表回顾何时用什么
- scikit-learn 算法实现的三大共性：**论文级数学严谨 + 工程级性能优化 + 一致 API**
- 配图：算法能力矩阵（样本数 × 特征数 × 任务类型）

### 使用指南与案例
- 算法选择流程图使用方法
- 各算法典型调参陷阱（SVM 的 γ/C、RF 的 max_features、K-Means 的 n_init、t-SNE 的 perplexity）
- 端到端案例：从数据加载到模型选择的完整 notebook 风格代码

### 配图清单
1. 算法版图思维导图（mermaid mindmap）
2. 线性模型求解器决策树（mermaid graph TD）
3. SVM 核技巧几何示意（概念图 + 说明）
4. 集成学习族谱（mermaid graph TD）
5. K-Means Lloyd vs Elkan 对比（mermaid flowchart + 概念图）
6. PCA 5 求解器选择（mermaid graph TD）
7. 近邻算法选择流程（mermaid graph TD）
8. 算法能力矩阵（表格 + 说明）

---

## 五、第 3 篇详细大纲：深度思考——框架哲学与启示

**文件**：ReadCode/03_深度思考_框架哲学与启示.md

### 总（开篇立论）
1. 核心命题：scikit-learn 的伟大不在于「实现了哪些算法」，而在于「定义了一种机器学习的通用语法」
2. 三层抽象：算法实现层 → API 契约层 → 生态协议层
3. 本篇导览：从「看代码」到「看哲学」

### 分（哲学深挖）

#### 3.1 「Estimator」抽象 —— 机器学习的通用接口
- 与 Python `file-like`、`iterable` 类比：接口即协议
- 为何不用 ABC 强制？鸭子类型 + 测试驱动的契约执行
- `fit/predict/transform` 三件套：映射了「学习 → 推断 → 转换」的认知模型
- **深刻洞察**：Estimator 把「学习」从「计算」中解耦——fit 是学习，predict 是计算
- mermaid：Estimator 抽象的语义层

#### 3.2 「约定优于配置」—— 一致性的源泉
- `__init__` 不做逻辑：让 clone / set_params / GridSearch 成为可能
- `<name>__<param>` 嵌套命名空间：把「超参图」拉平成一维字典
- 下划线后缀的「学得属性」：用命名约定区分「参数」与「状态」
- **深刻洞察**：这不是「代码风格」，而是「元编程友好」的工程选择——让反射式工具（GridSearch、Pipeline）成为可能
- mermaid：超参命名空间展开示意

#### 3.3 「可组合性」—— Pipeline 作为机器学习的「Unix 管道」
- Unix 哲学：`cat | grep | sort` → sklearn 哲学：`Imputer | Scaler | PCA | SVM`
- `FeatureUnion` = 并行 fork-join
- `ColumnTransformer` = 按列分派
- 元数据路由 = 让「上下文」（sample_weight、groups）像数据一样流动
- **深刻洞察**：scikit-learn 把 ML 工作流变成了「数据流图」，这是后来 ML pipeline 框架（Kubeflow、Airflow ML）的启蒙
- mermaid：Pipeline = Unix 管道类比图

#### 3.4 「三层并行」—— 性能工程的优雅分层
- joblib（进程/线程）→ OpenMP（Cython nogil）→ BLAS（NumPy/SciPy）
- 每层独立可控、互不干扰、避免过订阅
- `_openmp_helpers.pyx` 的条件编译：同一份代码，有/无 OpenMP 都能跑
- **深刻洞察**：这是「渐进增强」哲学——单线程能跑，多核能加速，分布式能扩展（Dask joblib backend）
- mermaid：三层并行的「套娃」结构

#### 3.5 「测试即规范」—— 用 60+ 通用检查定义「什么是合法 Estimator」
- `check_estimator` 不是测试，是「规范的可执行形式」
- `parametrize_with_checks`：每个 estimator × 每个 check = 一个测试用例
- `Tags` 系统：让规范随能力差异而分支（sparse？nan？multioutput？）
- **深刻洞察**：scikit-learn 用测试套件定义了「机器学习组件的兼容契约」——这是它能成为生态中心的根本
- mermaid：测试 = 规范的映射

#### 3.6 「优雅降级」—— 跨后端、跨架构的韧性设计
- OpenMP 可选 → 退化为单线程
- BLAS ILP64 / LP64 自适应
- Array API：NumPy → CuPy / PyTorch / dpnp
- `set_output(transform_output="pandas"|"polars")`：输出容器可切换
- **深刻洞察**：scikit-learn 不绑定任何单一计算后端——这是它能穿越「CPU 时代 → GPU 时代 → 异构时代」的根本
- mermaid：多后端适配层

#### 3.7 「生态守护者」—— 不止是库，是协议
- scikit-learn-contrib 模板：降低第三方兼容成本
- SLEP（Sklearn Enhancement Proposals）：像 PEP 一样的演进治理
- `set_output` / `metadata_routing` / `Array API`：主动让出「实现权」，只守「接口权」
- **深刻洞察**：scikit-learn 的战略是「我不实现所有算法，但我定义所有算法如何被调用」——这是平台思维，不是库思维
- mermaid：scikit-learn 作为「协议中心」的生态图

#### 3.8 给框架设计者的七条启示
1. **接口优先于实现**：先定 fit/predict，再谈算法
2. **命名即协议**：下划线后缀、`__` 嵌套——细节决定可组合性
3. **测试即规范**：用通用测试套件替代文档式契约
4. **分层降级**：每层可选，缺一层也能跑
5. **元编程友好**：反射式工具（GridSearch）比新算法更有价值
6. **生态 > 库**：守接口、放实现
7. **数学严谨 + 工程极致**：论文引用 + Cython 内核，两者缺一不可

### 总（收束与升华）
- 一句话铭记：**scikit-learn 是机器学习世界的「Python 之禅」——一致、可组合、可扩展、可信赖**
- 「永不忘记」的三个画面：
  1. `clf.fit(X, y).predict(X_test)` —— 一行代码背后的契约
  2. `Pipeline([('scaler', StandardScaler()), ('svm', SVC())])` —— Unix 管道的 ML 版
  3. `GridSearchCV` 的超参网格 —— 因为命名规范，所以可被反射
- 配图：scikit-learn 哲学罗盘

### 使用指南与案例
- 如何编写自定义 Estimator 并通过 `check_estimator`
- 如何把第三方模型（XGBoost）包装成 sklearn-compliant
- 如何用 `set_output` 让 Pipeline 输出 DataFrame
- 真实部署案例：sklearn + ONNX + 边缘设备的模型生命周期

### 配图清单
1. 三层抽象示意（mermaid graph TD）
2. Estimator 语义层（mermaid graph LR）
3. 超参命名空间展开（mermaid graph LR）
4. Pipeline = Unix 管道类比（mermaid graph LR）
5. 三层并行套娃（mermaid graph TD）
6. 测试 = 规范映射（mermaid graph LR）
7. 多后端适配层（mermaid graph TD）
8. 协议中心生态图（mermaid graph TD）
9. 哲学罗盘（概念图 + 说明）

---

## 六、Mermaid 语法规范（写作时严格遵守，写完后逐图校验）

为避免 mermaid 渲染失败，全部图表遵循以下规范：

1. **图类型统一用小写**：`graph` / `flowchart` / `sequenceDiagram` / `classDiagram` / `mindmap`
2. **方向关键字**：`graph TD`（自上而下）/ `graph LR`（左右）/ `graph BT` / `graph RL`
3. **节点 ID 用纯字母数字**，不含空格 / 特殊字符；显示文本用方括号或引号
4. **含特殊字符的标签必须用引号**：`A["含 (括号) 的文本"]`
5. **箭头语法**：`-->`（实线）、`-.->`（虚线）、`==>`（粗线）、`---`（无箭头）
6. **classDiagram 的属性/方法用 `+`/`-` 前缀**，类型用 `:` 分隔
7. **sequenceDiagram 的参与者用 `participant` 声明**，消息用 `->>` / `-->>`
8. **mindmap 用缩进表示层级**，根节点不加方括号
9. **不使用 `subgraph` 嵌套超过 2 层**，避免渲染异常
10. **不使用 `<br/>` 换行**，改用引号包裹的多行或 `\n`（部分渲染器支持）
11. **注释用 `%%` 行首**
12. **样式用 `classDef` + `class`**，不内联 style

**写完后校验流程**：
- 逐图人工读一遍语法
- 用 mermaid CLI 在线预览工具或 `npx mmdc` 校验（若环境允许）
- 重点检查：方括号配对、引号配对、箭头方向、特殊字符转义

---

## 七、配图与说明规范

每张图遵循「图 + 题注 + 说明段」三段式：

```
![图 N：标题](图片路径或 mermaid 代码块)
**图 N 说明**：一句话点题。
**详细解读**：2-4 句解释图中的关键信息、为何这样设计、读者应记住什么。
```

- 概念图（非 mermaid）使用文本生成的 ASCII / 表格 / 列表替代，避免外链图片失效
- mermaid 图直接以代码块嵌入，渲染由 Markdown viewer 完成

---

## 八、使用指南与案例规范

每篇末尾固定一节「使用指南与案例」，包含：
1. **安装与环境**：最小可运行命令
2. **5 分钟上手**：端到端代码（含数据加载 → 建模 → 评估）
3. **进阶技巧**：3-5 个该篇主题相关的实战 tip
4. **常见陷阱**：3-5 个坑点 + 解决方案

---

## 九、写作风格约束

- **总分总**：每篇 = 开篇综述 + 分章节深挖 + 收束总结；每章 = 章首导语 + 分点论述 + 章末小结
- **长篇深度**：不追求短，追求透彻；每篇目标 8000-15000 字
- **代码引用**：引用项目内代码用相对路径 + 行号锚点（如 `sklearn/base.py#L165`）
- **论文引用**：标注作者 + 年份 + 期刊/会议，重要论文给出完整出处
- **数学公式**：用 LaTeX 行内 `$...$` 与块级 `$$...$$`
- **语言**：中文为主，专业术语保留英文原词（如 Estimator、Pipeline、Cython）

---

## 十、执行顺序

1. 创建 `ReadCode/` 目录（已完成）
2. 撰写第 1 篇 `01_项目全景_架构与设计哲学.md`
3. 撰写第 2 篇 `02_算法原理_从数学到实现.md`
4. 撰写第 3 篇 `03_深度思考_框架哲学与启示.md`
5. 三篇写完后，统一做一次 mermaid 语法校验与修正
6. 生成总览索引 `README.md`（可选，若用户需要）

---

## 十一、预期产出

- `ReadCode/01_项目全景_架构与设计哲学.md`（约 12000 字 + 6 张图）
- `ReadCode/02_算法原理_从数学到实现.md`（约 15000 字 + 8 张图）
- `ReadCode/03_深度思考_框架哲学与启示.md`（约 10000 字 + 9 张图）
- 合计约 37000 字 + 23 张 mermaid/概念图，覆盖三大维度

---

> **本计划已就绪，等待用户确认后开始执行。**
