# scikit-learn 代码分析文档撰写计划

## 任务概述

为 `/workspace` 下的 scikit-learn 项目（版本 `1.10.dev0`）撰写一组共 **3 篇**长篇代码分析文档，保存到 `/workspace/ReadCode/` 文件夹。每篇文档采用**总—分—总**写作风格，配 mermaid 图并配文字说明，包含使用指南与实战案例，并在文末对 mermaid 语法做一次集中自检与纠错。

文档使用**中文**撰写（与用户输入语言一致），代码块/标识符保持英文。

## 探索结论（Phase 1 已完成）

通过对代码库的系统探索，已确认以下关键事实，作为三篇文档的素材依据：

- **项目定位**：scikit-learn 是构建在 NumPy/SciPy 之上的经典机器学习库，BSD-3-Clause 许可，`pyproject.toml` 要求 Python ≥ 3.11。
- **顶层入口** `sklearn/__init__.py` 极轻量，使用 PEP 562 `__getattr__` 懒加载 36 个子模块，公开 API 仅有 `clone` / `get_config` / `set_config` / `config_context` / `show_versions`。
- **核心抽象** `sklearn/base.py`：`BaseEstimator` + 一组 Mixin（`ClassifierMixin` / `RegressorMixin` / `TransformerMixin` / `ClusterMixin` / `OutlierMixin` / `DensityMixin` / `MetaEstimatorMixin` 等）。约定：`__init__` 只存参数不加逻辑；`fit` 返回 `self`；拟合属性以 `_` 结尾；`get_params`/`set_params` 通过 `inspect.signature` 内省 `__init__` 自动派生；`clone` 自 1.3 起走 `__sklearn_clone__` 协议。
- **三层校验体系**：
  1. `_parameter_constraints` + `validate_parameter_constraints`（声明式构造参数校验，见 `sklearn/utils/_param_validation.py`，提供 `Interval` / `StrOptions` / `Options` / `HasMethods` / `MissingValues` / `Hidden` 等约束类型）。
  2. `validate_data` / `check_array` / `check_is_fitted`（运行时数据与拟合状态校验，见 `sklearn/utils/validation.py`）。
  3. `__sklearn_tags__` + `get_tags`（向通用测试与元估计器广告能力，见 `sklearn/utils/_tags.py`，1.6 起改为 `@dataclass(slots=True)` 协作式继承）。
- **`@_fit_context(prefer_skip_nested_validation=...)`** 统一包裹 `fit`/`partial_fit`，串联参数校验、配置跳过、callback 上下文。
- **元数据路由** `sklearn/utils/_metadata_requests.py`：`MetadataRequest`（消费者）/ `MetadataRouter`（路由者）+ `process_routing`；通过 `set_config(enable_metadata_routing=True)` 启用；`SIMPLE_METHODS` 与 `COMPOSITE_METHODS`（`fit_transform`/`fit_predict` 派生）。
- **DataFrame 互操作** `sklearn/utils/_set_output.py`：`_SetOutputMixin` 通过 `__init_subclass__` 在类创建时包裹 `transform`/`fit_transform`，`ContainerAdapterProtocol` + 注册的 Pandas/Polars 适配器，`set_output(transform=...)` API。
- **Pipeline/组合层**：`sklearn/pipeline.py`（`Pipeline` / `FeatureUnion` / `make_pipeline`，1.10 引入 `transform_input`）、`sklearn/compose/_column_transformer.py`（异构数据核心，用 `narwhals.stable.v2` 抽象 dataframe）。
- **模型选择层** `sklearn/model_selection/`：`_split.py`（CV 切分器，`BaseCrossValidator` + 14+ 具体类）、`_search.py`（`GridSearchCV` / `RandomizedSearchCV`）、`_validation.py`（`cross_val_score` / `cross_validate` / `learning_curve` / `_fit_and_score`）、`_classification_threshold.py`（`FixedThresholdClassifier` / `TunedThresholdClassifierCV`）、`_search_successive_halving.py`（实验性）。
- **算法模块**：`linear_model` / `svm` / `tree` / `ensemble` / `neighbors` / `cluster` / `decomposition` / `manifold` / `mixture` / `neural_network` / `gaussian_process` / `naive_bayes` / `preprocessing` / `feature_extraction` / `feature_selection` / `impute` / `inspection` / `covariance` / `cross_decomposition` / `calibration` / `discriminant_analysis` / `multioutput` / `multiclass` / `semi_supervised` / `callback` / `frozen` / `metrics` / `datasets`。每个子包通过 `__init__.py` 再导出公开类。
- **Cython 策略**：约 50 个 `.pyx`（含多个 `.pyx.tp` tempita 模板生成 float32/float64 特化版本）。`.pxd` 头文件供跨模块 `cimport`。典型模式：Python `_classes.py` 是薄壳，将字符串配置映射到 Cython 类（如 `tree/_classes.py` 把 `"gini"` → `_criterion.Gini`，`"best"` → `_splitter.BestSplitter`，并把 `Tree` / `DepthFirstTreeBuilder` / `BestFirstTreeBuilder` 从 `_tree.pyx` 导入）。关键扩展：`tree/_tree.pyx`（C++ `Node` 结构 + 构建器 + CCP 剪枝）、`svm/_libsvm.pyx`+`_liblinear.pyx`（包装捆绑的 C++ 库）、`linear_model/_sgd_fast.pyx.tp`+`_sag_fast.pyx.tp`+`_cd_fast.pyx`、`cluster/_k_means_*.pyx`、`ensemble/_hist_gradient_boosting/*.pyx`、`manifold/_barnes_hut_tsne.pyx`、`utils/_cython_blas.pyx`（轻量 BLAS 包装）、`utils/_openmp_helpers.pyx`。
- **构建系统**：meson + meson-python + Cython ≥ 3.1。根 `meson.build` 声明 `c/c++/cython`，编译器版本门槛（GCC ≥ 8、MSVC ≥ 19.20）。`sklearn/meson.build` 显式 OpenMP 探测、numpy C API 锁定 `NPY_1_22_API_VERSION`、Cython 3.1+ 构建共享 `_cyutility` 模块以兼容 freethreading。子包构建顺序受 `.pxd` cimport 依赖约束：`__check_build` → `_loss` → `utils` → `metrics` → `cluster` → … → `tree`。
- **测试**：`sklearn/tests/test_common.py` 配合 `sklearn/utils/estimator_checks.py` + `sklearn/utils/_test_common/instance_generator.py` 跑通用合规测试电池；`asv_benchmarks/` 用 airspeed velocity 追踪历史性能；`examples/` 是 sphinx-gallery 结构化示例（~30 个子目录，按算法族组织）。
- **配置/工具**：`pyproject.toml` 中 `ruff` 禁用一切相对导入（`TID252`）、`CPY001` 版权头检查；`towncrier` 管理 `doc/whats_new/upcoming_changes/` 按 module/类型分片的变更日志；`spin` 提供开发命令。

## 目标产出

在 `/workspace/ReadCode/` 下创建以下 3 个 Markdown 文件：

| # | 文件名 | 主题 | 配图（mermaid） |
|---|--------|------|-----------------|
| 1 | `01_总体架构与设计理念.md` | 项目定位、顶层结构、模块全景、构建系统、设计哲学 | 包级架构图、模块依赖图、构建流水线图、设计哲学关系图 |
| 2 | `02_核心抽象与API契约.md` | `BaseEstimator`/Mixin/Tags、参数校验、数据校验、元数据路由、`set_output`、Pipeline/ColumnTransformer、模型选择 | 类继承关系图、Estimator 生命周期时序图、参数校验流程图、Metadata Routing 数据流图、Pipeline 内部结构图、CV 切分流程图 |
| 3 | `03_实现细节与性能优化.md` | Cython 架构与构建、典型算法实现深潜（决策树 / SGD / KMeans / 直方图 GB）、并行与 BLAS、测试与基准体系、使用指南与案例、Mermaid 自检 | Cython 模块 cimport 依赖图、决策树构建调用链图、SGD 训练循环图、KMeans Lloyd/Elkan 流程图、HistGB 直方图构建图、并行任务调度图 |

每篇文档统一结构：
1. **开篇综述**（总）：交代本篇定位、覆盖范围、阅读对象、与上下两篇的关系。
2. **分章节深入**（分）：每节先概念后代码，关键代码用 `file:///` 链接引用真实路径与行号区间，配 mermaid 图并附文字说明。
3. **使用指南与案例**（分）：可复制的最小示例 + 一个略复杂案例（用 `sklearn.datasets` 自带数据集）。
4. **总结**（总）：呼应开篇，凝练本篇要点、给出延伸阅读。
5. **Mermaid 自检**（分）：列出本篇用到的所有 mermaid 代码块，逐个核对语法、对有问题的进行纠正（标注“原写法 / 修正后”）。

## 三篇文档详细大纲

### 第 1 篇：`01_总体架构与设计理念.md`

**开篇综述**
- scikit-learn 是什么、解决什么问题、在 SciPy 生态中的位置
- 本系列三篇的递进关系（架构 → 契约 → 实现）

**第一节：项目全景与顶层入口**
- `README.rst` 摘要：定位、依赖矩阵（Python/NumPy/SciPy/joblib/narwhals/threadpoolctl）、安装方式
- `sklearn/__init__.py` 逐段解读：版本号、OpenMP 环境变量 workaround、`_distributor_init`、`__check_build`、`_submodules` 名单、PEP 562 懒加载 `__getattr__`、`__all__`、`setup_module` 测试种子
- 配图 1：**包级架构图**（mermaid `flowchart`，展示 `sklearn` 顶层入口 → 36 个子包 → 公开 API）
- 文字说明：为什么用懒加载（导入开销、循环依赖规避）

**第二节：模块地图与依赖分层**
- 按职能分组列出全部子包（监督 / 无监督 / 半监督 / 数据处理 / 模型选择与评估 / 元学习器 / 工具与扩展），每个子包给一行说明 + `__init__.py` 路径
- 配图 2：**模块依赖分层图**（mermaid `flowchart LR`，分层：入口层 → 元估计器层（pipeline/compose/model_selection/multiclass/multioutput/calibration）→ 算法层（linear_model/svm/tree/ensemble/...）→ 基础设施层（base/utils/_config）→ Cython 扩展层）
- 文字说明：分层带来的可测试性与可替换性

**第三节：构建系统**
- `pyproject.toml` 关键配置：`mesonpy` 后端、依赖下限、`ruff` 规则、`towncrier` 切片、`spin` 命令、`pytest` 选项（`faulthandler_timeout`、`thread_unsafe_fixtures`）
- 根 `meson.build`：编译器门槛、OpenMP 探测、`install_subdir('sklearn')`
- `sklearn/meson.build`：numpy C API 锁定、Cython 编译选项、`_cyutility` 共享模块、子包构建顺序
- 以 `sklearn/tree/meson.build` 与 `sklearn/svm/meson.build` 为例对比 C 扩展 vs C++ 静态库的链接方式
- 配图 3：**构建流水线图**（mermaid `flowchart TD`：源码 `.pyx`/`.py` → `cython_gen`/`cython_gen_cpp` → `.c`/`.cpp` → 编译器 → 链接 OpenMP/numpy → wheel；tempita 模板 `.pyx.tp` → `.pyx` 的预处理分支）
- 文字说明：构建顺序为何受 `.pxd` cimport 约束

**第四节：设计哲学**
- 提炼 6 条核心理念，每条配一段说明 + 一个代码引用：
  1. **约定优于继承**：`fit` 返回 `self`、`__init__` 只存参数、拟合属性 `_` 后缀、`__` 嵌套参数语法
  2. **三层校验互锁**：声明式参数校验 / 运行时数据校验 / Tags 能力广告
  3. **薄壳 + Cython 内核**：Python 易用、Cython 性能
  4. **可组合性优先**：Pipeline/ColumnTransformer/FeatureUnion/Metadata Routing
  5. **泛化测试驱动**：`check_estimator` 通用电池
  6. **向后兼容的演进**：`deprecated` 装饰器、`InconsistentVersionWarning`、1.6 Tags 重构
- 配图 4：**设计哲学关系图**（mermaid `mindmap` 或 `flowchart`，6 条理念之间的支撑关系）
- 文字说明：理念之间如何相互支撑

**使用指南与案例**
- 安装与首个模型：`pip install -U scikit-learn` + 鸢尾花 `LogisticRegression` 5 行示例
- 案例：用 `make_classification` 生成数据 → `train_test_split` → `StandardScaler` + `RandomForestClassifier` 组成 `Pipeline` → `cross_val_score` 评估 → 完整可运行脚本
- 引导读者进入第 2 篇

**总结**
- 凝练：scikit-learn = 懒加载入口 + 分层模块 + 约定驱动的统一 API + 薄壳 Cython 架构 + meson 构建

**Mermaid 自检**
- 列出本篇 4 张图的 mermaid 源码，逐张核对：节点 ID 唯一、`-->` 方向、特殊字符用引号包裹、`subgraph` 闭合、`mindmap` 节点缩进、不混用不支持的箭头语法。如有问题给出“原写法 → 修正后”。

---

### 第 2 篇：`02_核心抽象与API契约.md`

**开篇综述**
- 上承第 1 篇的架构，下启第 3 篇的实现：本篇聚焦"所有估计器共同遵守的契约"

**第一节：`BaseEstimator` 与 Mixin 体系**
- `sklearn/base.py` 逐段解读：`clone` → `_clone_parametrized` → `BaseEstimator` 的 `_get_param_names` / `get_params(deep=True)` / `set_params` / `__sklearn_clone__` / `__repr__` / `__getstate__`+`__setstate__`（带 `_sklearn_version`）/ `__sklearn_tags__` / `_validate_params`
- Mixin 表格：`ClassifierMixin` / `RegressorMixin` / `TransformerMixin(_SetOutputMixin)` / `ClusterMixin` / `BiclusterMixin` / `OneToOneFeatureMixin` / `ClassNamePrefixFeaturesOutMixin` / `DensityMixin` / `OutlierMixin` / `MetaEstimatorMixin` / `MultiOutputMixin` / `_UnstableArchMixin`，各列：所在行、设置的 `estimator_type`、提供的默认方法、MRO 位置约定
- `is_classifier` / `is_regressor` / `is_clusterer` / `is_outlier_detector` 辅助函数
- `@_fit_context` 装饰器工作机制
- 配图 1：**类继承关系图**（mermaid `classDiagram`，`BaseEstimator` ← 各 Mixin；`DecisionTreeClassifier` 同时继承 `ClassifierMixin` 与 `BaseDecisionTree`，展示 MRO）
- 文字说明：Mixin 必须在左侧的 MRO 约定

**第二节：Tags 系统**
- `sklearn/utils/_tags.py`：`InputTags` / `TargetTags` / `TransformerTags` / `ClassifierTags` / `RegressorTags` / `Tags` dataclass
- `get_tags(estimator)` 协作式继承机制：每个 Mixin 的 `__sklearn_tags__` 调 `super()` 后修改并返回
- 与 1.6 之前 dict-based `_get_tags` 的对比
- 配图 2：**Tags 协作继承流程图**（mermaid `flowchart`，展示 `get_tags(est)` → `est.__sklearn_tags__()` → 沿 MRO 链 `super().__sklearn_tags__()` 各层修改字段）
- 文字说明：Tags 如何驱动 `check_estimator` 跳过不适用测试

**第三节：参数校验（声明式）**
- `sklearn/utils/_param_validation.py`：`InvalidParameterError`、`validate_parameter_constraints`、`make_constraint` 分发、`validate_params` 装饰器
- 约束类型清单：`Interval`（`Integral`/`Real`/`RealNotInt`、`closed`）、`StrOptions`、`Options`、`HasMethods`、`MissingValues`、`Hidden`、字符串快捷约束（`"array-like"`/`"sparse matrix"`/`"random_state"`/`"boolean"`/`"verbose"`/`"cv_object"`/`"nan"`）
- 以 `BaseDecisionTree._parameter_constraints` 为例展示真实用法
- 配图 3：**参数校验流程图**（mermaid `flowchart TD`：`fit` 入口 → `@_fit_context` → `_validate_params` → `validate_parameter_constraints` → 遍历 `_parameter_constraints` → 任一约束满足即通过 → 否则 `InvalidParameterError`）
- 文字说明：`Hidden` 的用途（隐藏内部约束不暴露给用户错误信息）

**第四节：运行时数据校验与拟合状态**
- `sklearn/utils/validation.py` 重点函数：`check_array` / `check_X_y` / `check_random_state` / `check_consistent_length` / `_check_feature_names_in` / `_check_n_features` / `_check_sample_weight` / `validate_data`（新统一入口）/ `check_is_fitted` / `_is_fitted`
- `__sklearn_is_fitted__()` 自定义协议、`requires_fit` tag 的影响
- `NotFittedError` 抛错时机
- 配图 4：**Estimator 生命周期时序图**（mermaid `sequenceDiagram`：用户 `fit(X,y)` → 参数校验 → 数据校验 → 训练 → 设置 `_` 属性 → `predict(X)` → `check_is_fitted` → 数据校验 → 推断）
- 文字说明：`n_features_in_` / `feature_names_in_` 如何在 `predict` 时做一致性检查

**第五节：元数据路由（Metadata Routing）**
- `sklearn/utils/_metadata_requests.py`：`SIMPLE_METHODS` / `COMPOSITE_METHODS`、`MetadataRequest`（消费者）/ `MetadataRouter`（路由者）/ `MethodMapping` / `MethodPair` / `process_routing`
- 用户侧 API：`est.set_fit_request(sample_weight=True)`、`set_config(enable_metadata_routing=True)`
- 路由者侧 API：`get_metadata_routing()` 返回 `MetadataRouter`
- 以 `Pipeline` 把 `sample_weight` 路由到中间 `StandardScaler`（`set_fit_request`）和终估计器为例
- 配图 5：**Metadata Routing 数据流图**（mermaid `flowchart LR`：用户调用 → `process_routing(router, obj, method)` → 对每个子估计器按 `MethodMapping` 取出消费的 metadata → 传入对应方法）
- 文字说明：`alias` 取值（`str`/`True`/`False`/`None`/`UNUSED`/`WARN`）的语义

**第六节：DataFrame 输出与 `set_output`**
- `sklearn/utils/_set_output.py`：`ContainerAdapterProtocol`、`PandasAdapter` / `PolarsAdapter`、`ContainerAdaptersManager`、`_get_output_config`、`_wrap_data_with_container`、`_wrap_method_output`、`_SetOutputMixin.__init_subclass__`、`set_output`、`_safe_set_output`
- 配图 6：**`set_output` 工作机制图**（mermaid `flowchart`：类定义 → `__init_subclass__` 包裹 `transform` → 运行时 `_get_output_config` 合并全局+估计器配置 → `_wrap_data_with_container` 调 `get_feature_names_out` + adapter.create_container）
- 文字说明：为什么 sparse 输出不会被包装

**第七节：Pipeline 与 ColumnTransformer**
- `sklearn/pipeline.py`：`Pipeline` 的 `steps` / `transform_input`（1.10）/ `memory` / `_final_estimator_has` / `available_if` 动态暴露终估计器方法 / `_cached_transform`
- `sklearn/compose/_column_transformer.py`：`transformers` 三元组、`"drop"`/`"passthrough"`、`make_column_selector`、`remainder`、`sparse_threshold`、`verbose_feature_names_out`、`narwhals` 抽象
- `sklearn/utils/metaestimators.py`：`_BaseComposition` 的 `__` 嵌套参数 get/set、`available_if` 描述符
- 配图 7：**Pipeline 内部结构图**（mermaid `flowchart`：`Pipeline.steps` 列表 → 各步 `fit_transform` 链式传递 `X` → 终步 `fit`；`ColumnTransformer` 多路并行 → `hstack`）
- 文字说明：`transform_input` 解决的"中间步需要未变换的验证集"问题

**第八节：模型选择层**
- `sklearn/model_selection/_split.py`：`BaseCrossValidator` 抽象、`_UnsupportedGroupCVMixin` / `GroupsConsumerMixin`、14+ 切分器速查表、`check_cv` / `train_test_split`
- `_validation.py`：`cross_val_score` / `cross_validate` / `cross_val_predict` / `learning_curve` / `validation_curve` / `_fit_and_score` / `_safe_split` / joblib 并行
- `_search.py`：`ParameterGrid` / `ParameterSampler` / `GridSearchCV` / `RandomizedSearchCV` / multimetric scoring
- `_classification_threshold.py`：`FixedThresholdClassifier` / `TunedThresholdClassifierCV`
- 配图 8：**CV 切分与评分流程图**（mermaid `flowchart TD`：`cross_validate(est,X,y,cv)` → `check_cv` → 遍历 `(train_idx,test_idx)` → joblib 并行 `_fit_and_score` → `_safe_split` → `clone(est).fit` → `score` → 聚合）
- 文字说明：`_safe_split` 如何处理 `pairwise` tag（同时切行列）

**使用指南与案例**
- 案例 1（参数校验）：构造一个 `Interval(Real, 0, None, closed="left")` 约束的自定义估计器，触发 `InvalidParameterError`
- 案例 2（Tags）：自定义 `TransformerMixin` 子类，覆写 `__sklearn_tags__` 关闭 `requires_fit`，演示 `check_is_fitted` 跳过
- 案例 3（Metadata Routing）：`Pipeline` + `StandardScaler` + `LogisticRegression`，把 `sample_weight` 同时路由给 scaler 与 LR
- 案例 4（set_output）：`ColumnTransformer` + `set_output(transform="pandas")`，输出 pandas DataFrame
- 案例 5（GridSearchCV）：在 `make_classification` 数据上对 `SVC` 做 `C` × `gamma` 网格搜索，输出最佳参数与 `cv_results_`

**总结**
- 凝练：契约 = `BaseEstimator` 协议 + Mixin 类型标签 + 三层校验 + 路由与组合 + DataFrame 互操作；这是 scikit-learn 一切算法实现的"宪法"

**Mermaid 自检**
- 列出本篇 8 张图源码，逐张核对：`classDiagram` 关系箭头（`<|--` 继承、`<|..` 实现、`o--` 聚合）、`sequenceDiagram` 的 `participant`/`->>`/`Note over`、`flowchart` 子图闭合、节点文本含特殊字符（`(`、`)`、`:`）是否加引号。对有问题的给出"原写法 → 修正后"。

---

### 第 3 篇：`03_实现细节与性能优化.md`

**开篇综述**
- 上承第 2 篇契约，本篇回答"契约在底层如何被高效实现"

**第一节：Cython 架构总览**
- `.pyx` / `.pxd` / `.pyx.tp` 三种文件角色
- 薄壳模式：`_classes.py`（Python）映射字符串 → Cython 类（以 `tree` 为例：`CRITERIA_CLF` / `CRITERIA_REG` / `DENSE_SPLITTERS` / `SPARSE_SPLITTERS`）
- tempita 模板：float32/float64 特化（`_sgd_fast.pyx.tp` / `_sag_fast.pyx.tp` / `_ball_tree.pyx.tp` / `_kd_tree.pyx.tp` / `_weight_vector.pyx.tp` / `_seq_dataset.pyx.tp` / `_dist_metrics.pyx.tp`）
- 配图 1：**Cython 模块 cimport 依赖图**（mermaid `flowchart LR`：`utils/_random.pxd` / `_cython_blas.pxd` / `_typedefs.pxd` / `_heap.pxd` / `_sorting.pxd` / `_bitset.pxd` / `_fast_dict.pxd` / `_vector_sentinel.pxd` / `_openmp_helpers.pxd` → 被各算法 `.pyx` `cimport`；`metrics/_dist_metrics.pxd` ← `cluster`/`neighbors`；`tree/_tree.pxd` ← `ensemble`）
- 文字说明：meson 子包构建顺序的根因

**第二节：决策树实现深潜**
- `sklearn/tree/_tree.pyx`：`Node` 结构 + `NODE_DTYPE` numpy dtype 镜像（`left_child`/`right_child`/`feature`/`threshold`/`left_cat_bitsets`/`impurity`/`n_node_samples`/`weighted_n_node_samples`/`missing_go_to_left`）、`TREE_LEAF=-1` / `TREE_UNDEFINED=-2` 常量、`DepthFirstTreeBuilder` / `BestFirstTreeBuilder`、`_build_pruned_tree_ccp` / `ccp_pruning_path`、C++ `libcpp.vector`/`stack`/`heap`
- `sklearn/tree/_criterion.pyx`：`Criterion` 基类 + `Gini` / `Entropy` / `MSE` / `MAE` / `Poisson` 等，`_splitter.pyx`：`BestSplitter` / `RandomSplitter`（含 sparse 变体），`_partitioner.pyx`：分区逻辑
- `sklearn/tree/_classes.py`：`BaseDecisionTree` 主流程（`fit` → 选 builder → `build` → 可选 CCP 剪枝 → `predict` 走 `Tree.predict`），`DecisionTreeClassifier` / `ExtraTreeClassifier`（用 `RandomSplitter`）
- 配图 2：**决策树构建调用链图**（mermaid `flowchart TD`：`DecisionTreeClassifier.fit` → `_fit_context` → 参数/数据校验 → 选 `DepthFirstTreeBuilder` → `builder.build(X, y, ...)` → Cython 循环：`splitter_node_split` → `criterion.reset`/`update` → 找最优切分 → 推 stack → 直到叶节点 → 可选 `ccp_pruning_path` → 回写 `tree_` 属性）
- 文字说明：`NODE_DTYPE` 镜像如何让 Python 端零拷贝访问节点数组

**第三节：SGD 线性模型实现深潜**
- `sklearn/linear_model/_sgd_fast.pyx.tp`：tempita 生成 `SGDOnlineClassifier64` 等，`WeightVector` / `Dataset` 抽象、`LossFunction` 族（`Hinge` / `Log` / `ModifiedHuber` / `SquaredLoss` / `Huber` / `EpsilonInsensitive`）、`_plain_sgd` 主循环
- `sklearn/utils/_seq_dataset.pyx.tp`：`ArrayDataset` / `CSRDataset`（float32/64 特化），`sklearn/utils/_weight_vector.pyx.tp`：`WeightVector` 支持 L2 正则
- `sklearn/linear_model/_stochastic_gradient.py`：`SGDClassifier` / `SGDRegressor` Python 薄壳、`_partial_phases`、early stopping、`learning_rate` 调度
- 配图 3：**SGD 训练循环图**（mermaid `flowchart TD`：epoch 循环 → 样本 shuffle → `WeightVector.wscale` 惰性缩放 → 取样本 → `loss_func.dloss` → `WeightVector.add` 更新 → L2 正则 → `penalty` → 进度回调）
- 文字说明：`wscale` 惰性缩放避免每次乘法的优化技巧

**第四节：KMeans 实现深潜**
- `sklearn/cluster/_kmeans.py`：`KMeans` / `MiniBatchKMeans` / `BisectingKMeans`，`_kmeans_single_elkan` / `_kmeans_single_lloyd` 调度
- `sklearn/cluster/_k_means_lloyd.pyx` / `_k_means_elkan.pyx`（用三角不等式剪枝）/ `_k_means_minibatch.pyx` / `_k_means_common.pyx`（`_euclidean_dense_dense` / `_euclidean_sparse_dense` 等）
- `KMeans` 单步：分配（`labels_`）+ 更新中心 + 中心收敛检查 + 惯性 `inertia_`
- 配图 4：**KMeans Lloyd vs Elkan 流程图**（mermaid `flowchart`：Lloyd = 全量距离计算；Elkan = 维护 `lower_bounds[i,k]` + `upper_bound[i]` + 中心移动距离，利用三角不等式跳过距离重算）
- 文字说明：Elkan 何时优于 Lloyd（低维、簇数适中）

**第五节：直方图梯度提升（HistGB）实现深潜**
- `sklearn/ensemble/_hist_gradient_boosting/`：`gradient_boosting.py`（`HistGradientBoostingClassifier` / `Regressor`）、`grower.py`（`TreeGrower`）、`binning.py`（分箱）、`predictor.py`、`_binning.pyx` / `_histogram.pyx` / `splitting.pyx` / `_predictor.pyx` / `_gradient_boosting.pyx` / `common.pyx`
- 训练流程：分箱（`_map_to_bins`）→ 每轮计算负梯度 → `TreeGrower` 直方图 + 找最优切分 → 叶节点值 → `learning_rate` 缩放累加
- 直方图减法加速：兄弟节点直方图相减
- 配图 5：**HistGB 直方图构建与切分图**（mermaid `flowchart TD`：分箱 → 计算根直方图 → `find_best_split` 遍历特征/阈值 → 增益计算 → 子节点：兄弟直方图 = 父 − 当前 → 递归直到 `max_leaf_nodes`/`min_samples_leaf` → 叶值 `update_leaves`）
- 文字说明：HistGB 相对传统 GB（`_gb.py`）的速度优势来源

**第六节：并行与 BLAS**
- `sklearn/utils/parallel.py`：joblib `Parallel` / `delayed` 包装、与 OpenMP 的层级关系
- `sklearn/utils/_openmp_helpers.pyx`：`prange` 并行模板
- `sklearn/utils/_cython_blas.pyx`：自带轻量 BLAS 包装（`_dot`/`_asum`/`_axpy`/`_gemm` 等），避免硬依赖 cblas
- `threadpoolctl` 控制嵌套并行（OpenMP + BLAS OpenMP）的过订阅
- 配图 6：**并行任务调度图**（mermaid `flowchart`：`cross_validate` → joblib 进程/线程池 → 各 worker 内 `clone(est).fit` → Cython `prange` → threadpoolctl 限制 BLAS 线程）
- 文字说明：`KMP_DUPLICATE_LIB_OK` 的来由（macOS 多 OpenMP 库冲突）

**第七节：测试与基准体系**
- `sklearn/utils/estimator_checks.py` + `sklearn/tests/test_common.py` + `sklearn/utils/_test_common/instance_generator.py`：通用合规电池，按 tags 选用检查
- `asv_benchmarks/`：airspeed velocity 历史性能追踪，`benchmarks/<module>.py` 按 module 组织
- `benchmarks/`：ad-hoc 对比脚本
- `examples/`：sphinx-gallery 结构化示例（按算法族分目录）
- 配图 7：**测试体系关系图**（mermaid `flowchart LR`：`test_common.py` ← `instance_generator` 枚举所有估计器 → `check_estimator` → 按 tags 选择 `check_*` 子检查 → 各 `<module>/tests/test_*.py` 算法专用测试）
- 文字说明：如何为新估计器写最小合规测试

**第八节：自定义估计器实战（综合契约+实现）**
- 实现一个 `TemplateEstimator(RegressorMixin, BaseEstimator)`：声明 `_parameter_constraints`、`__init__` 只存参数、`fit` 用 `@_fit_context` + `validate_data`、设置 `coef_`、`predict` 走 `check_is_fitted`、覆写 `__sklearn_tags__` 声明 `poor_score=True`、跑 `check_estimator` 通过
- 文字说明：每一步对应本系列哪一篇哪一节

**使用指南与案例**
- 案例 1（决策树可视化）：`export_graphviz` + `plot_tree` 在鸢尾花上的输出，对照 `tree_` 内部 `Node` 数组
- 案例 2（SGD 早期停止）：`SGDClassifier(early_stopping=True, validation_fraction=0.1)` 在 `make_classification` 上的训练曲线
- 案例 3（KMeans 比较）：Lloyd vs Elkan 在不同维度/簇数下的 `inertia_` 与耗时
- 案例 4（HistGB vs GradientBoosting）：同一数据集上两者训练时间与 R² 对比
- 案例 5（并行 CV）：`cross_validate(n_jobs=4)` 配合 `threadpoolctl` 限制 BLAS 线程，观察 wall-time

**总结**
- 凝练：薄壳 + Cython 内核 + 分箱/三角不等式/惰性缩放等算法技巧 + joblib/OpenMP 双层并行 + 通用测试电池，共同支撑 scikit-learn 的"易用 + 高效"

**Mermaid 自检**
- 列出本篇 7 张图源码，逐张核对：`flowchart` 节点 id 与文本、`subgraph` 标题、循环/分支用 `-->|label|`、长文本用 `<br/>` 换行、避免在节点文本里出现未转义的 `(` `)` `:` `;`。对有问题的给出"原写法 → 修正后"。

## Assumptions & Decisions

1. **语言**：文档与说明用中文，代码标识符保留英文。理由：用户输入为中文，且 `AGENTS.md` 与系统提示要求语言一致。
2. **配图形式**：统一使用 mermaid（用户明确点名"mermaid 语法"）。不生成 `<img>` 栅格图（避免 placeholder；图像生成指南针对 web 页面，不适用于 markdown 文档）。每张图后跟"**图 X 说明**"小段文字。
3. **代码引用**：所有引用真实代码均用 `file:///workspace/...` 可点击链接（按系统提示的 CODE REFERENCES 规则），关键代码段用 markdown 代码块短引用并标注行号区间。
4. **三篇长度**：每篇允许长篇，但不堆砌；遵循"总分总"——开篇综述 + 分节深入 + 使用指南与案例 + 总结 + Mermaid 自检。
5. **使用指南与案例**：每篇文末设独立"使用指南与案例"小节，用 `sklearn.datasets` 自带数据集保证可复现。
6. **Mermaid 自检**：每篇末尾设"Mermaid 自检"小节，列出本篇全部 mermaid 代码块，逐张核对语法并对有问题的给出"原写法 → 修正后"。重点检查：节点 id 唯一、特殊字符加引号、`subgraph` 闭合、`classDiagram` 箭头方向、`sequenceDiagram` 语法、`mindmap` 缩进、不混用不支持的语法。
7. **文件夹**：在 `/workspace/ReadCode/` 下创建（若不存在则在执行阶段创建）。
8. **覆盖范围**：三篇覆盖架构/契约/实现三层，算法实现深潜挑选 4 个有代表性的（决策树=纯 Cython C++、SGD=tempita 模板、KMeans=多种算法变体、HistGB=现代直方图加速），不逐一深潜全部算法模块。
9. **不修改源码**：本任务仅产出文档，不改动 `sklearn/` 任何源文件。

## Verification Steps

1. 确认 `/workspace/ReadCode/` 下存在 3 个 `.md` 文件，文件名与上表一致。
2. 每篇文档开头有"开篇综述"、文末有"总结"与"Mermaid 自检"小节，符合总分总结构。
3. 每篇文档至少 4 张 mermaid 图，每张图后跟"图 X 说明"文字段。
4. 每篇文档有"使用指南与案例"小节，包含至少 3 个可运行案例（用 `sklearn.datasets` 自带数据）。
5. 所有代码引用使用 `file:///workspace/...` 链接，路径真实存在。
6. Mermaid 自检小节对每张图给出核对结论，对有问题的给出"原写法 → 修正后"。
7. 在 IDE 预览中渲染三篇 markdown，确认所有 mermaid 图能正常显示（无语法错误）。
8. 在文末附上 AI 协作披露（按 `AGENTS.md` 要求）：
   > This pull request includes code written with the assistance of AI. The code has **not yet been reviewed** by a human.
   （中文版：本系列文档由 AI 协助撰写，尚未经人工审阅。）

## 执行顺序（实现阶段）

1. 创建 `/workspace/ReadCode/` 目录。
2. 写第 1 篇 `01_总体架构与设计理念.md`：开篇综述 → 4 节正文 → 使用指南与案例 → 总结 → Mermaid 自检 → AI 披露。
3. 写第 2 篇 `02_核心抽象与API契约.md`：开篇综述 → 8 节正文 → 使用指南与案例 → 总结 → Mermaid 自检 → AI 披露。
4. 写第 3 篇 `03_实现细节与性能优化.md`：开篇综述 → 8 节正文 → 使用指南与案例 → 总结 → Mermaid 自检 → AI 披露。
5. 通读三篇，核对所有 `file:///` 链接路径真实、mermaid 语法无误、总分总结构完整。
