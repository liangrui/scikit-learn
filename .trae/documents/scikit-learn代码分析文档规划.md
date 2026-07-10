# scikit-learn 代码分析文档规划

> 目标：对 `main` 分支的 scikit-learn 代码库进行系统性源码分析，输出一套采用「总分总」写作风格、配图完备、含使用指南与案例的中文技术文档，保存到 `/workspace/ReadCode/` 目录。

---

## 一、当前状态分析（Phase 1 探索结论）

### 1.1 项目身份确认

- **项目**：scikit-learn（机器学习库）
- **版本**：`1.10.dev0`（开发分支）
- **分支**：当前在 `main` 分支，与 `origin/main` 同步（`6b9e392 TST Fix test_frozen.py not thread safe (#34449)`），无需 `git pull`
- **许可证**：BSD-3-Clause
- **构建系统**：Meson + Cython（`meson.build` + `pyproject.toml`）

### 1.2 代码规模与结构（基于实际探索）

| 维度 | 数量/说明 |
|------|----------|
| 顶层 Python 模块 | `sklearn/` 下 38 个子包 + 14 个顶层 `.py` 文件 |
| Cython 扩展 | **47 个 `.pyx` 文件**，228 处 `cimport`，覆盖 tree/cluster/ensemble/svm/linear_model/neighbors/metrics/utils 等 |
| 算法子模块 | cluster、ensemble、linear_model、svm、tree、decomposition、preprocessing、model_selection、neighbors、neural_network、mixture、manifold、gaussian_process、covariance、cross_decomposition、semi_supervised、impute、feature_extraction、feature_selection、compose、datasets、inspection、calibration 等 |
| 测试 | `sklearn/tests/` + 各子模块 `tests/` 子目录，由 `pytest` 驱动，`utils/estimator_checks.py` 提供通用估计器测试套件 |
| 示例 | `examples/` 按主题分目录，所有脚本以 `plot_` 前缀命名，由 sphinx-gallery 自动渲染 |
| 性能基准 | `benchmarks/`（扁平 `bench_*.py` / `bench_plot_*.py`）+ `asv_benchmarks/`（asv 框架） |
| 文档 | `doc/` Sphinx RST，含 user_guide、API reference、whats_new（v0.13~v1.10）、testimonials |

### 1.3 核心架构关键发现（来自源码阅读）

1. **协议优于继承**：`fit` / `predict` / `transform` / `score` 协议 + duck typing，第三方估计器可无缝接入
2. **Mixin 组合模式**：`ClassifierMixin` / `RegressorMixin` / `TransformerMixin` / `ClusterMixin` / `OutlierMixin` / `DensityMixin` / `BiclusterMixin` / `MetaEstimatorMixin` 等，**Mixin 必须在 MRO 左侧先于 `BaseEstimator`**
3. **Tags 系统**（`utils/_tags.py`）：`@dataclass(slots=True)` 描述估计器能力（`estimator_type`、`input_tags`、`target_tags`、`classifier_tags`、`regressor_tags`、`transformer_tags`），通过 `__sklearn_tags__()` 链式聚合
4. **分层验证**：`_parameter_constraints` 类属性 + `_validate_params()` + `_fit_context` 装饰器 + `check_array` / `check_X_y` 数据验证 + `estimator_checks.py` 通用测试套件
5. **配置系统**（`_config.py`）：thread-local 存储，`get_config` / `set_config` / `config_context` 三件套，11 个可配置项
6. **元数据路由**（SLEP006）：`_MetadataRequester` + `MetadataRouter` + `MethodMapping` + `process_routing`，由 `enable_metadata_routing` 开关控制
7. **Pipeline / FeatureUnion**：基于 `_BaseComposition`，用 `available_if` 装饰器按需暴露方法，支持 `passthrough` / `drop` / `None` 占位符，`memory` 参数通过 `joblib.Memory` 缓存
8. **Cython 性能层**：性能关键路径（树分裂、K-Means 迭代、SGD 更新、成对距离）几乎全部 Cython 化；`svm/` 包装 libsvm/liblinear C++ 库；`utils/_cython_blas.pyx` 直接调 BLAS
9. **依赖分层**：`_config.py` → `utils/` → `base.py` → `metrics/_scorer.py` / `model_selection/_split.py` → `pipeline.py`，`base.py` 中通过方法内延迟导入规避循环依赖

### 1.4 关键文件路径清单（已读）

- `/workspace/sklearn/__init__.py` — 包入口、子模块懒加载、`__version__`
- `/workspace/sklearn/base.py` — `BaseEstimator` + 全部 Mixin + `clone` + `_fit_context`
- `/workspace/sklearn/pipeline.py` — `Pipeline` + `FeatureUnion` + `make_pipeline`
- `/workspace/sklearn/_config.py` — thread-local 配置系统
- `/workspace/sklearn/utils/__init__.py` — 工具聚合层
- `/workspace/sklearn/utils/_tags.py` — Tags dataclass 体系
- `/workspace/sklearn/utils/_param_validation.py` — 参数约束系统
- `/workspace/sklearn/utils/estimator_checks.py` — 通用估计器测试套件
- `/workspace/sklearn/utils/validation.py` — `check_array` / `check_is_fitted`
- `/workspace/sklearn/metrics/_scorer.py` — scorer 工厂与注册表
- `/workspace/sklearn/model_selection/_split.py` — 14 个交叉验证分裂器
- `/workspace/sklearn/tree/_classes.py` — 决策树实现（依赖 `_tree.pyx` / `_criterion.pyx` / `_splitter.pyx`）
- `/workspace/pyproject.toml` — 项目配置、依赖、ruff/mypy/cython-lint 规则
- `/workspace/AGENTS.md` — AI 协作规约（强制披露要求）

---

## 二、文档总体设计

### 2.1 写作风格：「总分总」

**全局总分总**：
- **总（开篇 2 篇）**：项目全景 + 整体架构
- **分（中间 9 篇）**：按子系统/模块族详细剖析
- **总（收尾 2 篇）**：设计模式总结 + 使用指南与案例

**单篇内部总分总**：每篇文档统一结构
1. **总**：开篇「本篇导读」+ 核心结论速览
2. **分**：分小节深入剖析（设计意图 → 源码解读 → 关键细节 → 配图/mermaid）
3. **总**：结尾「本篇小结」+ 关联阅读

### 2.2 文档清单（共 13 篇 + 1 篇导航 = 14 个 Markdown 文件）

#### 第一部分：总（开篇概览，2 篇）

| 序号 | 文件名 | 主题 |
|------|--------|------|
| 00 | `README.md` | 文档导航、阅读路径、版本说明 |
| 01 | `01_项目全景与设计哲学.md` | 项目历史、定位、设计理念、技术栈、目录结构、构建系统 |

#### 第二部分：分（核心架构 + 模块剖析，9 篇）

| 序号 | 文件名 | 主题 |
|------|--------|------|
| 02 | `02_整体架构与模块依赖.md` | 分层架构图、模块依赖关系、循环依赖规避、入口流程 |
| 03 | `03_核心API协议_base_pipeline.md` | `BaseEstimator` + Mixin 体系 + `clone` + `_fit_context` + `Pipeline`/`FeatureUnion` |
| 04 | `04_工具系统与验证机制.md` | `utils/` 全景：`validation.py` / `_tags.py` / `_param_validation.py` / `_set_output.py` / `_array_api.py` |
| 05 | `05_估计器验证与测试体系.md` | `estimator_checks.py` 通用测试、`check_estimator`、参数约束、拟合状态检查 |
| 06 | `06_模型选择与评估指标.md` | `model_selection/`（14 个分裂器 + GridSearch + cross_val）+ `metrics/`（scorer 工厂 + 50+ 指标） |
| 07 | `07_决策树与集成学习.md` | `tree/`（Cython 核心）+ `ensemble/`（RF / AdaBoost / GBDT / HistGBDT / Stacking / Voting） |
| 08 | `08_线性模型与SVM.md` | `linear_model/`（45+ 类）+ `svm/`（libsvm/liblinear 包装） |
| 09 | `09_聚类与降维.md` | `cluster/`（KMeans / DBSCAN / HDBSCAN / 层次 / 谱）+ `decomposition/`（PCA / NMF / ICA / LDA） |
| 10 | `10_预处理与特征工程.md` | `preprocessing/`（Scaler / Encoder / Transformer）+ `feature_extraction/` + `feature_selection/` + `compose/` |
| 11 | `11_近邻与神经网络及其它.md` | `neighbors/`（BallTree / KDTree）+ `neural_network/`（MLP / RBM）+ `manifold/` + `gaussian_process/` + `mixture/` |
| 12 | `12_Cython性能扩展与构建系统.md` | 47 个 `.pyx` 文件分类、`.pxd` 接口、meson 构建、`.pyx.tp` 模板、OpenMP/BLAS 绑定 |

#### 第三部分：总（总结与实践，2 篇）

| 序号 | 文件名 | 主题 |
|------|--------|------|
| 13 | `13_设计模式总结与最佳实践.md` | 协议/Mixin/Tags/路由/装饰器等设计模式提炼、API 约定、扩展开发指南 |
| 14 | `14_使用指南与综合案例.md` | 安装、配置、入门 5 分钟、经典工作流、综合案例（分类/回归/聚类/流水线/调参）、常见陷阱 |

### 2.3 配图策略

**每篇文档至少包含 1 张配图**，分两类：

1. **示意图（text_to_image API 生成）**：保存到 `ReadCode/images/`，markdown 用相对路径引用
   - 调用方式：`https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt={URL编码的prompt}&image_size={square_hd|landscape_4_3|landscape_16_9}`
   - 图片用途：项目理念图、架构隐喻图、模块全景图等概念性插图
   - 命名规则：`images/<文档序号>_<主题>.png`，如 `images/01_sklearn_ecosystem.png`

2. **结构化图表（Mermaid）**：用于架构图、依赖图、流程图、类图、时序图
   - 每篇文档 2-5 个 mermaid 图
   - 用途：模块依赖、类继承、调用流程、状态机等

### 2.4 案例策略

- **入门案例**：每篇核心模块文档（07-11）包含 1-2 个新写的精简可运行示例（10-30 行）
- **进阶案例**：引用 `examples/` 目录中的官方示例，说明路径与亮点
- **综合案例**：第 14 篇含 4-5 个端到端工作流（分类、回归、聚类、流水线、超参调优）

---

## 三、各文档详细内容规划

### 00. README.md（文档导航）

**内容**：
- 文档总目标与适用读者
- 14 篇文档清单表格（序号 / 标题 / 难度 / 预计阅读时长 / 关联源码路径）
- 推荐阅读路径（3 条）：新手路径 / 架构师路径 / 算法工程师路径
- 项目版本信息（1.10.dev0，main 分支 commit `6b9e392`）
- 配图说明（images/ 目录 + mermaid 语法版本）
- AI 协作披露声明（按 AGENTS.md 要求）

**配图**：1 张文档地图（text_to_image：知识图谱风格）

### 01. 项目全景与设计哲学

**总分总结构**：
- **总**：scikit-learn 一句话定位 + 核心数据（40+ 模块、47 Cython 文件、BSD 协议、2007 年起源）
- **分**：
  1. 项目历史与治理（David Cournapeau 2007 起源、Inria 主导、志愿者维护、sloan/inria/microsoft 资助）
  2. 设计哲学五原则：
     - 协议优于继承（fit/predict/transform）
     - 一致的 API（X/y 输入、`_` 后缀拟合属性）
     - 可组合（Pipeline/FeatureUnion/ColumnTransformer）
     - 性能与易用平衡（Python API + Cython 内核）
     - 可重现（`random_state` 全局约定）
  3. 技术栈依赖（NumPy ≥1.24 / SciPy ≥1.10 / joblib / threadpoolctl / narwhals）
  4. 顶层目录结构（基于 LS 实际结果）+ mermaid 树状图
  5. 构建系统（Meson + Cython + spin 命令）
  6. CI/CD 体系（.github/workflows 25+ workflow）
- **总**：本篇小结 + 设计哲学对后续阅读的指引

**配图**：1 张 text_to_image（scikit-learn 生态全景图：科学计算宇宙隐喻）+ 2 个 mermaid（目录树、构建流程）

### 02. 整体架构与模块依赖

**总分总结构**：
- **总**：架构分层一句话 + 核心结论（5 层架构）
- **分**：
  1. 五层架构图（mermaid）：
     - L1 配置层 `_config.py`
     - L2 工具层 `utils/`
     - L3 基类层 `base.py`
     - L4 评估/选择层 `metrics/` `model_selection/`
     - L5 算法层 `tree/` `ensemble/` `svm/` ...
  2. 依赖方向分析（自底向上）
  3. 循环依赖规避机制（`base.py` 中方法内延迟导入 `from sklearn.metrics import accuracy_score`）
  4. 入口加载流程（`sklearn/__init__.py` 的 `__getattr__` 懒加载）
  5. 子模块 `__init__.py` 的聚合层模式（私有前缀 `_` + `__all__` 显式声明）
  6. 实验性门控机制（`sklearn.experimental` + 模块级 `__getattr__`）
- **总**：分层架构的优势小结

**配图**：1 张 text_to_image（金字塔/洋葱层隐喻）+ 3 个 mermaid（五层架构、依赖图、加载时序）

### 03. 核心 API 协议：base + pipeline

**总分总结构**：
- **总**：估计器协议三件套一句话 + 类继承关系图
- **分**：
  1. `BaseEstimator` 源码精读：
     - `get_params` / `set_params` 嵌套参数语法（`<component>__<param>`）
     - `_get_param_names()` 反射 `__init__` 签名
     - `__getstate__` / `__setstate__` pickle 版本兼容
     - `__sklearn_clone__` / `clone()` 克隆机制
     - `__sklearn_tags__` 标签入口
     - `_validate_params` 钩子
  2. Mixin 体系逐一剖析（含 MRO 顺序约束）：
     - `ClassifierMixin` → `score` = `accuracy_score`
     - `RegressorMixin` → `score` = `r2_score`
     - `TransformerMixin` → `fit_transform` + `_SetOutputMixin`
     - `ClusterMixin` → `fit_predict`
     - `OutlierMixin` / `DensityMixin` / `BiclusterMixin`
     - `MetaEstimatorMixin` / `MultiOutputMixin`
     - `OneToOneFeatureMixin` / `ClassNamePrefixFeaturesOutMixin`
  3. `_fit_context` 装饰器工作原理（参数验证 + 配置上下文）
  4. `Pipeline` 深度剖析：
     - 顺序执行模型 + `available_if` 条件方法
     - `passthrough` / `None` / `drop` 占位符
     - `memory` 缓存机制（joblib.Memory）
     - `transform_input` 元数据传递
     - `__sklearn_tags__` 委托策略
     - metadata routing 支持
  5. `FeatureUnion` 并行拼接（joblib.Parallel + `_hstack`）
  6. `make_pipeline` / `make_union` 自动命名
- **总**：协议设计的可扩展性总结

**配图**：1 张 text_to_image（搭积木隐喻）+ 4 个 mermaid（类继承、Mixin MRO、Pipeline 数据流、clone 流程）

### 04. 工具系统与验证机制

**总分总结构**：
- **总**：`utils/` 是「瑞士军刀」一句话 + 子模块清单
- **分**：
  1. `utils/__init__.py` 聚合层设计
  2. `validation.py` 数据验证：
     - `check_array` 30+ 参数详解
     - `check_X_y` / `check_consistent_length`
     - `check_is_fitted` / `_is_fitted`（两种拟合状态声明方式）
     - `assert_all_finite` + `assume_finite` 配置
     - `_check_n_features` / `_check_feature_names_in`
  3. `_tags.py` Tags dataclass 体系（5 个 dataclass 字段全展开）
  4. `_param_validation.py` 参数约束：
     - 约束类型：`Interval` / `StrOptions` / `Options` / `HasMethods` / `MissingValues` / `Hidden`
     - 字符串别名：`"array-like"` / `"boolean"` / `"random_state"` / `"cv_object"`
     - `@validate_params` 函数级装饰器
     - `prefer_skip_nested_validation`
  5. `_set_output.py` 输出容器切换（pandas/polars/array）
  6. `_array_api.py` Array API 标准 dispatch
  7. `_metadata_requests.py` 元数据路由（SLEP006）
  8. `metaestimators.py`（`available_if` / `_BaseComposition` / `_safe_split`）
  9. `parallel.py` joblib 并行封装
  10. `_repr_html/` HTML 富表示
- **总**：工具层的「基础设施」价值总结

**配图**：1 张 text_to_image（瑞士军刀/工具箱隐喻）+ 3 个 mermaid（utils 子模块图、Tags 数据结构、参数验证流程）

### 05. 估计器验证与测试体系

**总分总结构**：
- **总**：scikit-learn 的「严格性」一句话（数百项通用检查）
- **分**：
  1. 三层验证体系全景：参数约束 + 数据验证 + 通用测试
  2. `estimator_checks.py` 架构：
     - `_yield_api_checks` / `_yield_checks` / `_yield_classifier_checks` / `_yield_regressor_checks` / `_yield_transformer_checks` / `_yield_cluster_checks`
     - 检查项分类（API 一致性、dtype、稀疏、pickle、Array API、F-contiguous、sample_weight 等）
  3. `check_estimator` 入口与 `parametrize_with_checks` pytest 装饰器
  4. Tags 驱动的动态测试选择
  5. 关键检查项源码精读：
     - `check_no_attributes_set_in_init`（__init__ 不存验证属性）
     - `check_estimators_overwrite_params`（克隆一致性）
     - `check_fit_score_takes_y`
     - `check_readonly_memmap_input`
     - `check_n_features_in_after_fitting`
     - `check_mixin_order`（Mixin 必须在 BaseEstimator 之前）
  6. 拟合状态检查协议（`_` 后缀属性 vs `__sklearn_is_fitted__`）
  7. 与 `pytest` 集成（`pyproject.toml` 中 `[tool.pytest.ini_options]`）
  8. CI 测试矩阵（unit-tests.yml + wheels.yml + cuda-ci.yml）
- **总**：测试体系如何保证 API 一致性总结

**配图**：1 张 text_to_image（质检流水线隐喻）+ 3 个 mermaid（三层验证、检查项分类、CI 流程）

### 06. 模型选择与评估指标

**总分总结构**：
- **总**：模型选择 + 评估指标一句话 + 模块关系图
- **分**：
  1. `model_selection/_split.py` 14 个分裂器分类：
     - KFold 系列（KFold / StratifiedKFold / RepeatedKFold / RepeatedStratifiedKFold）
     - Group 系列（GroupKFold / StratifiedGroupKFold / GroupShuffleSplit / LeaveOneGroupOut / LeavePGroupsOut）
     - Shuffle 系列（ShuffleSplit / StratifiedShuffleSplit）
     - 留一/留 P（LeaveOneOut / LeavePOut）
     - 时序（TimeSeriesSplit）
     - 预定义（PredefinedSplit）
  2. `BaseCrossValidator` 协议 + `_iter_test_indices` 抽象
  3. `check_cv` 输入检查器（整数→根据 y 自动选 StratifiedKFold/KFold）
  4. `train_test_split` 单次划分
  5. `GridSearchCV` / `RandomizedSearchCV` 超参搜索：
     - `cv` 参数路由
     - `refit` 策略
     - 多指标支持
     - metadata routing
  6. 实验性 `HalvingGridSearchCV` / `HalvingRandomSearchCV`（连续减半）
  7. `cross_val_score` / `cross_val_predict` / `cross_validate` / `learning_curve` / `validation_curve`
  8. 新增阈值调优：`FixedThresholdClassifier` / `TunedThresholdClassifierCV`
  9. `metrics/_scorer.py` 评分系统：
     - `_BaseScorer` / `_Scorer` / `_MultimetricScorer` / `_PassthroughScorer` / `_CurveScorer`
     - `make_scorer` 工厂
     - `get_scorer` / `get_scorer_names` / `check_scoring`
     - `_SCORERS` 注册表（50+ 预定义）
     - `greater_is_better=False` 翻转符号约定
  10. 指标函数分类（classification / regression / ranking / clustering / pairwise）
- **总**：选型与评估的统一接口总结

**配图**：1 张 text_to_image（沙漏/筛子隐喻）+ 4 个 mermaid（分裂器分类、GridSearch 流程、scorer 类图、CV 数据划分示意）

### 07. 决策树与集成学习

**总分总结构**：
- **总**：tree + ensemble 是「半壁江山」一句话 + 类关系图
- **分**：
  1. `tree/` 决策树核心：
     - `_tree.pyx` Tree 数据结构（节点 / children_left / children_right / feature / threshold / value）
     - `_criterion.pyx` 分裂准则（Gini / Entropy / MSE / MAE / Poisson）
     - `_splitter.pyx` 分裂器（BestSplitter / RandomSplitter）
     - `_partitioner.pyx` 分区器
     - `DepthFirstTreeBuilder` / `BestFirstTreeBuilder`
     - `_classes.py` Python 包装（DecisionTreeClassifier/Regressor + ExtraTree）
     - CCP 剪枝（`ccp_pruning_path` / `_build_pruned_tree_ccp`）
     - 可视化：`export_graphviz` / `export_text` / `plot_tree`
  2. `ensemble/_forest.py` 随机森林：
     - Bagging 思想 + 特征随机
     - `RandomForestClassifier/Regressor` / `ExtraTreesClassifier/Regressor`
     - `RandomTreesEmbedding`
     - 并行化（joblib + OpenMP）
  3. `ensemble/_bagging.py` 通用 Bagging
  4. `ensemble/_weight_boosting.py` AdaBoost
  5. `ensemble/_gb.py` 传统梯度提升：
     - `GradientBoostingClassifier/Regressor`
     - 损失函数（deviance / exponential）
     - `_gradient_boosting.pyx`
  6. `ensemble/_hist_gradient_boosting/` 直方图 GBDT（高性能）：
     - `_binning.pyx` 直方图分箱
     - `histogram.pyx` 直方图构建
     - `splitting.pyx` 分裂点查找
     - `_predictor.pyx`
     - 与 LightGBM/XGBoost 对比
  7. `ensemble/_stacking.py` Stacking
  8. `ensemble/_voting.py` Voting
  9. `ensemble/_iforest.py` IsolationForest
  10. `ensemble/_base.py` BaseEnsemble
- **总**：树模型与集成策略的演进总结

**配图**：1 张 text_to_image（森林隐喻）+ 5 个 mermaid（Tree 数据结构、Cython 模块依赖、RF 数据流、GBDT 迭代、Stacking 架构）

### 08. 线性模型与 SVM

**总分总结构**：
- **总**：linear_model（45+ 类）+ svm（libsvm 包装）一句话
- **分**：
  1. `linear_model/_base.py` 基础：
     - `LinearRegression`（OLS / SVD）
     - `SGDClassifier` / `SGDRegressor` 一类
  2. `linear_model/_ridge.py` Ridge 系列（含 CV / Classifier）
  3. `linear_model/_coordinate_descent.py` Lasso / ElasticNet（含 CV / 多任务）+ `_cd_fast.pyx`
  4. `linear_model/_least_angle.py` LARS 系列
  5. `linear_model/_logistic.py` LogisticRegression / LogisticRegressionCV
  6. `linear_model/_stochastic_gradient.py` SGD + `_sgd_fast.pyx.tp` 模板
  7. `linear_model/_sag.py` SAG / SAGA + `_sag_fast.pyx.tp`
  8. `linear_model/_bayes.py` BayesianRidge / ARDRegression
  9. `linear_model/_huber.py` / `_ransac.py` / `_theil_sen.py` / `_quantile.py` 鲁棒回归
  10. `linear_model/_glm` 广义线性模型（Poisson / Gamma / Tweedie）
  11. 路径函数族：`lasso_path` / `enet_path` / `lars_path`
  12. `svm/` 模块：
      - `_libsvm.pyx` / `_libsvm_sparse.pyx` / `_liblinear.pyx` 包装 C++ 库
      - `_classes.py` SVC / SVR / NuSVC / NuSVR / LinearSVC / LinearSVR / OneClassSVM
      - `_bounds.py` `l1_min_c`
      - 核函数机制（linear / poly / rbf / sigmoid / precomputed）
- **总**：线性模型的统一损失框架总结

**配图**：1 张 text_to_image（线性/超平面隐喻）+ 4 个 mermaid（linear_model 类图、Lasso 路径、SGD 训练流程、SVM 核映射）

### 09. 聚类与降维

**总分总结构**：
- **总**：无监督两大支柱一句话
- **分**：
  1. `cluster/` 聚类：
     - K-Means 家族（KMeans / MiniBatchKMeans / BisectingKMeans）+ 4 个 `.pyx`（Lloyd / Elkan / MiniBatch / common）
     - 密度聚类（DBSCAN + `_dbscan_inner.pyx` / OPTICS / HDBSCAN）
     - 层次聚类（AgglomerativeClustering / Birch / `_hierarchical_fast.pyx`）
     - 谱聚类（SpectralClustering / SpectralBiclustering / SpectralCoclustering）
     - AffinityPropagation / MeanShift / FeatureAgglomeration
  2. `decomposition/` 降维：
     - PCA 家族（PCA / IncrementalPCA / KernelPCA / SparsePCA / MiniBatchSparsePCA）
     - NMF 家族（NMF / MiniBatchNMF / `non_negative_factorization`）+ `_cdnmf_fast.pyx`
     - 独立成分（FastICA）+ 因子分析（FactorAnalysis）
     - 字典学习（DictionaryLearning / MiniBatchDictionaryLearning / SparseCoder）
     - 主题模型（LatentDirichletAllocation + `_online_lda_fast.pyx`）
     - TruncatedSVD（LSA）
  3. 聚类评估指标（adjusted_rand_score / v_measure_score / silhouette_score）
  4. 聚类与降维的协同（Pipeline + PCA + KMeans）
- **总**：无监督学习的统一接口总结

**配图**：1 张 text_to_image（星团/星座隐喻）+ 4 个 mermaid（聚类算法分类、K-Means 迭代、PCA 几何意义、NMF 分解）

### 10. 预处理与特征工程

**总分总结构**：
- **总**：数据准备的「最后一公里」一句话
- **分**：
  1. `preprocessing/` 全景：
     - 缩放器（StandardScaler / MinMaxScaler / MaxAbsScaler / RobustScaler）
     - 非线性变换（PowerTransformer / QuantileTransformer）
     - 离散化（KBinsDiscretizer / Binarizer）
     - 编码器（OneHotEncoder / OrdinalEncoder / TargetEncoder + `_target_encoder_fast.pyx`）
     - 特征生成（PolynomialFeatures + `_csr_polynomial_expansion.pyx` / SplineTransformer / FunctionTransformer）
     - 标签处理（LabelEncoder / LabelBinarizer / MultiLabelBinarizer）
     - KernelCenterer / Normalizer
  2. `compose/`：
     - `ColumnTransformer` 列变换组合
     - `TransformedTargetRegressor` 目标变换
  3. `feature_extraction/`：
     - `text.py`（CountVectorizer / TfidfVectorizer / HashingVectorizer + `_hashing_fast.pyx`）
     - `image.py`（patch_extract / grid_to_graph）
  4. `feature_selection/`：
     - `_from_model.py`（SelectFromModel）
     - `_rfe.py`（递归特征消除 RFE / RFECV）
     - `_sequential.py`（SequentialFeatureSelector）
     - `_univariate_selection.py`（SelectKBest / f_classif / mutual_info）
     - `_variance_threshold.py`
     - `_mutual_info.py`
  5. `_set_output` 输出容器协同
  6. Pipeline + ColumnTransformer 端到端工作流
- **总**：特征工程的组合艺术总结

**配图**：1 张 text_to_image（管道/工厂隐喻）+ 4 个 mermaid（预处理分类、ColumnTransformer 数据流、OneHot 编码示意、特征选择策略）

### 11. 近邻、神经网络与其它算法模块

**总分总结构**：
- **总**：剩余算法模块的「巡礼」一句话
- **分**：
  1. `neighbors/` 近邻方法：
     - 数据结构（BallTree / KDTree，`.pyx.tp` 模板生成多版本）
     - 分类/回归（KNeighborsClassifier/Regressor / RadiusNeighbors*）
     - 无监督（NearestNeighbors）
     - 图（KNeighborsTransformer / RadiusNeighborsTransformer）
     - 密度估计（KernelDensity）
     - 异常检测（LocalOutlierFactor）
     - 度量学习（NeighborhoodComponentsAnalysis）
     - `_quad_tree.pyx` / `_partition_nodes.pyx`
  2. `neural_network/`：
     - `MLPClassifier` / `MLPRegressor`（多层感知机 + `_stochastic_optimizers.py`）
     - `BernoulliRBM`（受限玻尔兹曼机）
  3. `manifold/` 流形学习：
     - t-SNE（`_barnes_hut_tsne.pyx`）
     - Isomap / LLE / MDS / SpectralEmbedding
  4. `gaussian_process/` 高斯过程：
     - GPR / GPC
     - kernels.py（RBF / Matern / RationalQuadratic / ...）
  5. `mixture/` 混合模型（GaussianMixture / BayesianGaussianMixture）
  6. `covariance/` 协方差估计
  7. `cross_decomposition/` PLS
  8. `semi_supervised/` 半监督（LabelPropagation / SelfTraining）
  9. `impute/` 缺失值填充（SimpleImputer / IterativeImputer / KNNImputer）
  10. `calibration.py` 概率校准
  11. `discriminant_analysis.py` LDA / QDA
  12. `naive_bayes.py` 朴素贝叶斯
  13. `dummy.py` 基线
  14. `isotonic.py` 保序回归（`_isotonic.pyx`）
  15. `kernel_approximation.py` 核近似（Nystroem / RBFSampler）
  16. `inspection/`（partial_dependence / permutation_importance）
- **总**：算法多样性背后的统一接口总结

**配图**：1 张 text_to_image（算法森林隐喻）+ 4 个 mermaid（近邻数据结构、MLP 结构、t-SNE 流程、GP 贝叶斯推断）

### 12. Cython 性能扩展与构建系统

**总分总结构**：
- **总**：Cython 是 scikit-learn 的「性能护城河」一句话
- **分**：
  1. 47 个 `.pyx` 文件分类统计（按模块分布表）
  2. `.pxd` 接口声明文件机制（C 类型共享）
  3. `.pyx.tp` Tempita 模板机制（生成单/双精度多版本）：
     - `_loss.pyx.tp` / `_sag_fast.pyx.tp` / `_sgd_fast.pyx.tp`
     - `_seq_dataset.pyx.tp` / `_weight_vector.pyx.tp`
     - `_dist_metrics.pyx.tp` / `_ball_tree.pyx.tp` / `_kd_tree.pyx.tp`
     - `_binary_tree.pxi.tp`
  4. `_build_utils/tempita.py` 模板处理
  5. meson 构建系统：
     - 顶层 `meson.build` + 各模块 `meson.build`
     - `cython_gen.process()` 调用
     - OpenMP 配置（`_openmp_helpers.pyx`）
     - BLAS 绑定（`_cython_blas.pyx`）
  6. 外部 C/C++ 库包装：
     - `svm/` 包装 libsvm / liblinear
     - `utils/murmurhash.pyx` MurmurHash
  7. `threadpoolctl` 集成（避免 OpenMP/BLAS 线程过度订阅）
  8. `KMP_DUPLICATE_LIB_OK` macOS OpenMP 冲突规避
  9. Array API 兼容（`_array_api.py` + vendor 的 `_array_api_compat_vendor.py`）
  10. 构建产物（`_check_build` 验证编译成功）
  11. spin 命令（`pyproject.toml` `[tool.spin]`）+ `spin install` / `spin test` / `spin docs`
  12. wheel 构建（`build_tools/wheels/build_wheels.sh` + cibuildwheel）
- **总**：性能工程的工程化总结

**配图**：1 张 text_to_image（涡轮/引擎隐喻）+ 4 个 mermaid（Cython 模块分布、.pyx.tp 模板流程、meson 构建流程、OpenMP/BLAS 线程模型）

### 13. 设计模式总结与最佳实践

**总分总结构**：
- **总**：scikit-learn 是「设计模式教科书」一句话
- **分**：
  1. 协议模式（fit/predict/transform/score）
  2. Mixin 组合模式（MRO 约束 + super 链）
  3. Tags 声明式能力描述模式
  4. 装饰器模式（`_fit_context` / `available_if` / `@validate_params`）
  5. 工厂模式（`make_scorer` / `make_pipeline` / `check_cv`）
  6. 模板方法（`BaseCrossValidator._iter_test_masks` → `_iter_test_indices`）
  7. 策略模式（核函数 / 损失函数 / 分裂准则）
  8. 组合模式（Pipeline / FeatureUnion / ColumnTransformer）
  9. 上下文管理器模式（`config_context` thread-local）
  10. 元估计器模式（MetaEstimatorMixin + 委托）
  11. 路由模式（SLEP006 MetadataRouter）
  12. 懒加载模式（`__init__.py` 的 `__getattr__`）
  13. API 约定速查（命名 / 参数顺序 / `_` 后缀 / `random_state` / `n_jobs`）
  14. 扩展开发指南（自定义估计器 8 步法 + 通过 `check_estimator`）
- **总**：设计模式的工程哲学升华

**配图**：1 张 text_to_image（建筑师/蓝图隐喻）+ 3 个 mermaid（设计模式关系图、自定义估计器步骤、check_estimator 流程）

### 14. 使用指南与综合案例

**总分总结构**：
- **总**：从源码理解回到工程实践一句话
- **分**：
  1. 安装指南（pip / conda / 源码编译三路径）
  2. 配置系统使用（`set_config` / `config_context` 全场景）
  3. 5 分钟入门（鸢尾花分类）
  4. 经典工作流 5 案例：
     - **案例 1：分类全流程**（数据加载 → 预处理 → Pipeline → GridSearchCV → 评估）—— 引用 `examples/model_selection/plot_grid_search_digits.py`
     - **案例 2：回归与特征选择**（California Housing + SelectFromModel + Ridge）—— 新写
     - **案例 3：文本分类**（20newsgroups + TfidfVectorizer + LogisticRegression）—— 引用 `examples/text/plot_document_classification_20newsgroups.py`
     - **案例 4：聚类与降维可视化**（PCA + KMeans + t-SNE）—— 新写
     - **案例 5：流水线与 ColumnTransformer**（混合类型特征处理）—— 引用 `examples/compose/plot_column_transformer_mixed_types.py`
  5. 模型持久化（pickle + `InconsistentVersionWarning` 注意事项）
  6. 性能调优（`n_jobs` / `working_memory` / `pairwise_dist_chunk_size` / Cython 路径）
  7. 常见陷阱（数据泄露 / 预处理在 CV 外 / 稀疏矩阵 / NaN 处理 / `random_state` 可重现性）
  8. 调试与可解释（`inspection.permutation_importance` / `partial_dependence` / `tree.plot_tree`）
  9. 与生态集成（pandas / polars / array_api / joblib / threadpoolctl）
- **总**：源码理解如何反哺工程能力总结

**配图**：1 张 text_to_image（工具箱/工匠隐喻）+ 4 个 mermaid（5 案例工作流、Pipeline+GridSearch 全景、模型持久化、调试工具栈）

---

## 四、Assumptions & Decisions（假设与决策）

### 4.1 范围决策（基于用户跳过澄清问题后的合理判断）

- **覆盖范围**：核心架构（base/pipeline/utils/config/metrics/model_selection）+ 8 大算法模块族 + Cython 性能层 + 设计模式总结 + 使用指南，共 14 篇
- **不单独成篇的模块**：`frozen/`、`experimental/`、`externals/`、`callback/` 等辅助/实验性模块在第 13 篇设计模式中提及
- **深度**：核心架构篇（02-06）源码级精读；算法模块篇（07-11）算法原理 + Cython 关键点；总结篇（13-14）模式提炼 + 案例驱动

### 4.2 配图决策

- **text_to_image 图片**：每篇 1 张，共 14 张，保存到 `ReadCode/images/`，使用 `landscape_16_9` 或 `landscape_4_3` 尺寸
- **Mermaid 图**：每篇 3-5 个，共约 50-60 个，覆盖架构图 / 类图 / 流程图 / 时序图 / 状态图
- **图片 prompt 风格**：技术示意图风格，避免文字过多，使用隐喻（森林/金字塔/管道/工具箱等）

### 4.3 案例决策

- **入门案例**：07-11 篇各含 1-2 个新写精简示例（10-30 行，可运行）
- **综合案例**：第 14 篇含 5 个端到端工作流，3 个引用官方 examples + 2 个新写
- **代码引用方式**：使用 CODE REFERENCES 语法（`file:///` 链接）引用项目源码

### 4.4 Mermaid 语法约束（写入时严格遵守，写入后自检）

1. 使用 `graph` 或 `flowchart` 关键字 + 方向（`TB` / `LR` / `RL` / `BT`）
2. 节点 ID 用英文/拼音，**不含中文标点**（中文标点会破坏 mermaid 解析）
3. 节点标签中的中文用方括号 `[中文]` 或圆括号 `(中文)` 包裹
4. 子图语法：`subgraph 标题` ... `end`
5. 链接语法：`-->` 实线 / `-.->` 虚线 / `==>` 加粗 / `---|标签|` 带标签
6. 类图用 `classDiagram`，时序图用 `sequenceDiagram`，状态图用 `stateDiagram-v2`
7. 避免 `<br/>` 在节点标签中（部分渲染器不支持，改用 `\n`）
8. 避免 `()` 在节点 ID 中（与圆括号节点语法冲突）
9. 注释用 `%%` 开头
10. 避免特殊字符 `#`、`&`、`<`、`>` 在未转义情况下使用

### 4.5 文件命名与编码

- 全部 UTF-8 编码
- 文件名：`<序号两位>_<中文主题>.md`，便于排序
- images 子目录：`images/<文档序号>_<英文短名>.png`

### 4.6 AGENTS.md 合规

- 每篇文档结尾附加 AI 协作披露声明（按 AGENTS.md 模板）
- 第 00 篇 README 全局声明一次

---

## 五、Verification Steps（验证步骤）

### 5.1 内容完整性验证

- [ ] 14 篇文档全部生成
- [ ] 每篇符合「总-分-总」结构（含「本篇导读」「本篇小结」）
- [ ] 每篇至少 1 张 text_to_image 配图 + 至少 2 个 mermaid 图
- [ ] 第 14 篇含 5 个综合案例
- [ ] 07-11 篇各含 1-2 个精简代码示例

### 5.2 Mermaid 语法自检

- [ ] 所有 mermaid 代码块关键字正确（graph/flowchart/classDiagram/sequenceDiagram/stateDiagram-v2）
- [ ] 节点 ID 无中文标点
- [ ] 子图配对完整（subgraph ↔ end 数量一致）
- [ ] 链接箭头语法正确
- [ ] 无 `<br/>` 滥用
- [ ] 对发现的语法问题逐一修正并记录

### 5.3 源码引用验证

- [ ] 所有 `file:///` 链接指向真实存在的文件路径
- [ ] 引用的源码行号准确（基于实际 Read 结果）

### 5.4 图片验证

- [ ] 14 张 text_to_image 图片全部成功生成并保存到 `ReadCode/images/`
- [ ] markdown 中图片引用路径正确（相对路径 `images/xxx.png`）

### 5.5 AGENTS.md 合规验证

- [ ] 每篇文档结尾含 AI 协作披露声明

---

## 六、实施顺序建议（执行阶段参考）

1. 创建 `ReadCode/` 与 `ReadCode/images/` 目录
2. 生成 14 张 text_to_image 配图（可并行分批）
3. 撰写 00 README.md（导航）
4. 撰写 01-02 总览篇
5. 撰写 03-06 核心架构篇（深度源码精读）
6. 撰写 07-12 算法模块篇
7. 撰写 13-14 总结与案例篇
8. 全局 mermaid 语法自检与修正
9. 最终核对清单

---

## 七、关键风险与缓解

| 风险 | 缓解措施 |
|------|----------|
| 文档篇幅过大导致单次输出截断 | 每篇独立成文，分批撰写；单篇控制在合理 token 范围 |
| text_to_image API 失败 | 失败时重试 1 次；仍失败则用 mermaid 替代并在该处标注 |
| 源码行号随版本漂移 | 全部基于当前 main 分支 commit `6b9e392` 的实际 Read 结果 |
| Mermaid 渲染兼容性差异 | 严格遵循 4.4 节语法约束；自检时模拟常见渲染器（GitHub / VSCode / Typora） |
| 算法原理描述准确性 | 仅描述源码中实际实现的逻辑，引用源码行号佐证；不引入未在源码中体现的数学推导 |

---

## 八、附录：探索阶段已读文件清单

| 文件 | 用途 |
|------|------|
| `/workspace/README.rst` | 项目说明、依赖、安装 |
| `/workspace/pyproject.toml` | 构建配置、依赖、ruff/mypy 规则 |
| `/workspace/AGENTS.md` | AI 协作规约 |
| `/workspace/sklearn/__init__.py` | 包入口、子模块列表、版本 |
| `/workspace/sklearn/base.py` | BaseEstimator + Mixin + clone + _fit_context |
| `/workspace/sklearn/tree/_classes.py` | 决策树实现（依赖 Cython） |
| `/workspace/sklearn/utils/_tags.py` | Tags dataclass 体系 |
| `/workspace/sklearn/pipeline.py`（经 search agent 阅读） | Pipeline + FeatureUnion |
| `/workspace/sklearn/_config.py`（经 search agent 阅读） | thread-local 配置 |
| `/workspace/sklearn/utils/__init__.py`（经 search agent 阅读） | 工具聚合层 |
| `/workspace/sklearn/metrics/_scorer.py`（经 search agent 阅读） | scorer 工厂 |
| `/workspace/sklearn/model_selection/_split.py`（经 search agent 阅读） | 14 个分裂器 |
| 各子模块 `__init__.py`（经 search agent 阅读） | 公共 API 清单 |
| `/workspace/examples/README.txt`（经 search agent 阅读） | 示例组织 |
| `/workspace/doc/index.rst.template`（经 search agent 阅读） | 文档结构 |
