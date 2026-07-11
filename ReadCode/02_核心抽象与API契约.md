# scikit-learn 代码分析（二）：核心抽象与 API 契约

> 本系列共三篇，按"总—分—总"递进展开：
> - 第 1 篇：总体架构与设计理念——回答"sklearn 长什么样、为什么这样设计"
> - **第 2 篇（本篇）**：核心抽象与 API 契约——回答"所有估计器共同遵守的规则是什么"
> - 第 3 篇：实现细节与性能优化——回答"这些规则在底层如何被高效实现"
>
> 阅读对象：希望深入理解 sklearn API 设计、想编写自定义估计器并融入 sklearn 生态的工程师。

---

## 开篇综述

第 1 篇勾勒了 sklearn 的整体骨架，提到 6 条设计哲学中第一条就是"约定优于继承"。本篇要回答的核心问题是：**这些"约定"具体是什么？它们如何在代码中被强制？**

sklearn 的"API 契约"不是某一份单独的规范文档，而是由以下要素**共同构成的体系**：
- [`sklearn/base.py`](file:///workspace/sklearn/base.py) 中的 `BaseEstimator` 基类与一组 Mixin
- [`sklearn/utils/_tags.py`](file:///workspace/sklearn/utils/_tags.py) 的 `__sklearn_tags__` 能力广告系统
- [`sklearn/utils/_param_validation.py`](file:///workspace/sklearn/utils/_param_validation.py) 的声明式参数校验
- [`sklearn/utils/validation.py`](file:///workspace/sklearn/utils/validation.py) 的运行时数据校验与拟合状态检查
- [`sklearn/utils/_metadata_requests.py`](file:///workspace/sklearn/utils/_metadata_requests.py) 的元数据路由
- [`sklearn/utils/_set_output.py`](file:///workspace/sklearn/utils/_set_output.py) 的 DataFrame 互操作
- [`sklearn/pipeline.py`](file:///workspace/sklearn/pipeline.py) 与 [`sklearn/compose/_column_transformer.py`](file:///workspace/sklearn/compose/_column_transformer.py) 的组合机制
- [`sklearn/model_selection/`](file:///workspace/sklearn/model_selection/) 的交叉验证与超参搜索

本篇采用"总—分—总"结构：先综述契约的整体形态（总），再分 8 节深入每一块（分），最后凝练为"宪法"（总）。理解了这套契约，就能解释为什么任意第三方估计器只要遵循约定就能被 `Pipeline` / `GridSearchCV` / `cross_validate` 无缝组合使用。

---

## 第一节：`BaseEstimator` 与 Mixin 体系

### 1.1 `BaseEstimator` 核心方法

[`BaseEstimator`](file:///workspace/sklearn/base.py#L165) 是所有估计器的根基，它的定义很轻：

```python
class BaseEstimator(ReprHTMLMixin, _HTMLDocumentationLinkMixin, _MetadataRequester):
    ...
```

它不提供 `fit` / `predict` / `transform`——这些由 Mixin 或子类提供。它只提供"参数管理"的基础设施。关键方法：

**`_get_param_names()` (classmethod, [第 218 行](file:///workspace/sklearn/base.py#L218))**：通过 `inspect.signature(cls.__init__)` 内省 `__init__` 签名，排除 `self` 与 `*args` / `**kwargs`，返回排序后的参数名列表。这是 `get_params` / `set_params` 的基础。

**`get_params(deep=True)` ([第 248 行](file:///workspace/sklearn/base.py#L248))**：迭代 `_get_param_names()`，返回 `{param_name: value}` 字典。`deep=True` 时递归对嵌套估计器调用 `get_params()`，用 `<key>__<subkey>` 约定扁平化。

**`set_params(**params)` ([第 400 行](file:///workspace/sklearn/base.py#L400))**：解析 `key__subkey` 路径，用 `defaultdict(dict)` 分组嵌套参数；标量参数直接 `setattr`，嵌套参数委托给 `valid_params[key].set_params(**sub_params)`。无效参数名抛 `ValueError`。

**`__sklearn_clone__(self)` ([第 444 行](file:///workspace/sklearn/base.py#L444))**：默认实现委托给 `_clone_parametrized`。

**`__getstate__` / `__setstate__` ([第 499–535 行](file:///workspace/sklearn/base.py#L499-L535))**：pickle 时写入 `_sklearn_version`；反序列化版本不一致抛 `InconsistentVersionWarning`。

**`__sklearn_tags__(self)` ([第 537 行](file:///workspace/sklearn/base.py#L537))**：返回默认 `Tags(estimator_type=None, ...)`，由 Mixin 覆写。

**`_validate_params()` ([第 546 行](file:///workspace/sklearn/base.py#L546))**：调用 `validate_parameter_constraints(self._parameter_constraints, self.get_params(deep=False), ...)`，由 `@_fit_context` 装饰器在 `fit` 入口触发。

### 1.2 `clone` 函数

模块级函数 [`clone(estimator, *, safe=True)`](file:///workspace/sklearn/base.py#L46) 自 1.3 起优先委托给 `estimator.__sklearn_clone__`：

```python
def clone(estimator, *, safe=True):
    if hasattr(estimator, "__sklearn_clone__") and not inspect.isclass(estimator):
        return estimator.__sklearn_clone__()
    return _clone_parametrized(estimator, safe=safe)
```

[`_clone_parametrized`](file:///workspace/sklearn/base.py#L100) 处理 dict / list / tuple / set 的递归克隆，对估计器实例调用 `get_params(deep=False)`、递归克隆每个参数值、用 `klass(**new_object_params)` 重新实例化、复制 `_metadata_request`、并保留 `_skl_callbacks`（CV 中跨克隆共享的回调）。注意：**clone 出来的是未拟合的新对象**——它会保留构造参数，但不保留以 `_` 结尾的拟合属性。

### 1.3 Mixin 体系

sklearn 用一组 Mixin 标记估计器类型并提供默认方法。所有 Mixin 都遵守一个 MRO 约定：**Mixin 必须在继承列表左侧**，例如 `class DecisionTreeClassifier(ClassifierMixin, BaseDecisionTree)`。这样 `BaseEstimator.__sklearn_tags__` 才能作为 MRO 链最右侧的默认实现。

| Mixin | 行号 | 设置 `estimator_type` | 提供的默认方法 |
|-------|------|----------------------|---------------|
| `ClassifierMixin` | [561](file:///workspace/sklearn/base.py#L561) | `"classifier"` | `score` = `accuracy_score` |
| `RegressorMixin` | [631](file:///workspace/sklearn/base.py#L631) | `"regressor"` | `score` = `r2_score`（多输出 `uniform_average`） |
| `ClusterMixin` | [719](file:///workspace/sklearn/base.py#L719) | `"clusterer"` | `fit_predict` = `fit` 后返回 `labels_` |
| `BiclusterMixin` | [773](file:///workspace/sklearn/base.py#L773) | — | `biclusters_` 属性、`get_indices` / `get_shape` / `get_submatrix` |
| `TransformerMixin(_SetOutputMixin)` | [875](file:///workspace/sklearn/base.py#L875) | — | `fit_transform` = `fit(...).transform(X)` |
| `OneToOneFeatureMixin` | [975](file:///workspace/sklearn/base.py#L975) | — | `get_feature_names_out` 返回输入特征（1:1） |
| `ClassNamePrefixFeaturesOutMixin` | [1021](file:///workspace/sklearn/base.py#L1021) | — | `get_feature_names_out` 加类名前缀（如 PCA → `["pca0", ...]`） |
| `DensityMixin` | [1069](file:///workspace/sklearn/base.py#L1069) | `"density_estimator"` | `score` no-op |
| `OutlierMixin` | [1112](file:///workspace/sklearn/base.py#L1112) | `"outlier_detector"` | `fit_predict` = `fit` 后 `predict`（返回 ±1） |
| `MetaEstimatorMixin` | [1194](file:///workspace/sklearn/base.py#L1194) | — | 空标记（持有 `estimator` 子估计器） |
| `MultiOutputMixin` | [1225](file:///workspace/sklearn/base.py#L1225) | — | 设置 `target_tags.multi_output=True` |
| `_UnstableArchMixin` | [1234](file:///workspace/sklearn/base.py#L1234) | — | 在 32-bit / PPC 上设 `non_deterministic` tag |

辅助类型判断函数：[`is_classifier`](file:///workspace/sklearn/base.py#L1245) / [`is_regressor`](file:///workspace/sklearn/base.py#L1271) / [`is_clusterer`](file:///workspace/sklearn/base.py#L1297) / [`is_outlier_detector`](file:///workspace/sklearn/base.py#L1320)，都通过 `get_tags(estimator).estimator_type` 判断。

### 1.4 `@_fit_context` 装饰器

[`_fit_context(*, prefer_skip_nested_validation)`](file:///workspace/sklearn/base.py#L1356) 是统一包裹 `fit` / `partial_fit` 的装饰器，做三件事：
1. 调 `estimator._validate_params()` 做参数校验（除非 `skip_parameter_validation` 配置开启，或是对已拟合估计器的 `partial_fit`）
2. 进入 `config_context(skip_parameter_validation=prefer_skip_nested_validation or global_skip_validation)` 避免嵌套校验
3. 进入 `callback_management_context(estimator)` 启用回调系统

这意味着所有子类的 `fit` 方法只要打上这个装饰器，就自动获得了参数校验、配置传递、回调注入。

### 1.5 配图 1：类继承关系图

```mermaid
classDiagram
    BaseEstimator <|-- ClassifierMixin
    BaseEstimator <|-- RegressorMixin
    BaseEstimator <|-- TransformerMixin
    BaseEstimator <|-- ClusterMixin
    BaseEstimator <|-- OutlierMixin
    BaseEstimator <|-- DensityMixin
    BaseEstimator <|-- MetaEstimatorMixin
    TransformerMixin <|-- StandardScaler
    ClassifierMixin <|-- DecisionTreeClassifier
    RegressorMixin <|-- DecisionTreeRegressor
    BaseEstimator <|-- BaseDecisionTree
    BaseDecisionTree <|-- DecisionTreeClassifier
    BaseDecisionTree <|-- DecisionTreeRegressor
    BaseDecisionTree <|-- ExtraTreeClassifier
    BaseDecisionTree <|-- ExtraTreeRegressor

    class BaseEstimator {
        +get_params(deep)
        +set_params(**params)
        +__sklearn_clone__()
        +__sklearn_tags__()
        +_validate_params()
    }
    class ClassifierMixin {
        +score(X, y) : accuracy
    }
    class TransformerMixin {
        +fit_transform(X, y)
    }
    class BaseDecisionTree {
        +fit(X, y)
        +predict(X)
    }
    class DecisionTreeClassifier {
        +predict_proba(X)
    }
```

**图 1 说明**：`BaseEstimator` 是所有类的根，提供参数管理基础设施；各 Mixin 标记类型并提供默认方法（如 `ClassifierMixin.score` 返回 accuracy）。`BaseDecisionTree` 同时被 `ClassifierMixin` 与 `DecisionTreeClassifier` 继承——这正是 sklearn 的 MRO 约定：`class DecisionTreeClassifier(ClassifierMixin, BaseDecisionTree)`，让类型标记（来自 ClassifierMixin）与算法实现（来自 BaseDecisionTree）共存，且 `BaseEstimator.__sklearn_tags__` 作为最右侧默认兜底。`StandardScaler` 直接继承 `TransformerMixin`（其内部又继承 `_SetOutputMixin`，提供 `set_output` 能力）。

---

## 第二节：Tags 系统

### 2.1 dataclass 层级

[`sklearn/utils/_tags.py`](file:///workspace/sklearn/utils/_tags.py) 在 1.6 版重构为 `@dataclass(slots=True)` 协作式继承。层级：

- **`InputTags`**（[第 10 行](file:///workspace/sklearn/utils/_tags.py#L10)）：`one_d_array` / `two_d_array`（默认 True）/ `three_d_array` / `sparse` / `categorical` / `string` / `dict` / `positive_only` / `allow_nan` / `pairwise`（预计算核/网格时同时切行列）
- **`TargetTags`**（[第 74 行](file:///workspace/sklearn/utils/_tags.py#L74)）：`required` / `one_d_labels` / `two_d_labels` / `positive_only` / `multi_output` / `single_output`（默认 True）
- **`TransformerTags`**（[第 115 行](file:///workspace/sklearn/utils/_tags.py#L115)）：`preserves_dtype`（默认 `["float64"]`）
- **`ClassifierTags`**（[第 135 行](file:///workspace/sklearn/utils/_tags.py#L135)）：`poor_score` / `multi_class`（默认 True）/ `multi_label`
- **`RegressorTags`**（[第 168 行](file:///workspace/sklearn/utils/_tags.py#L168)）：`poor_score`
- **`Tags`**（[第 186 行](file:///workspace/sklearn/utils/_tags.py#L186)）：顶层容器，含 `estimator_type`（`"classifier"` / `"regressor"` / `"transformer"` / `"clusterer"` / `"outlier_detector"` / `"density_estimator"` / `None`）、四个子 tag dataclass，以及 `array_api_support` / `no_validation` / `non_deterministic` / `requires_fit`（默认 True）/ `_skip_test` / `input_tags: InputTags`

### 2.2 `get_tags` 与协作式继承

[`get_tags(estimator)`](file:///workspace/sklearn/utils/_tags.py#L250) 是唯一规范入口：

```python
def get_tags(estimator) -> Tags:
    if isinstance(estimator, type):
        raise TypeError(...)
    try:
        return estimator.__sklearn_tags__()
    except AttributeError:
        raise AttributeError(...)
```

每个 Mixin 的 `__sklearn_tags__` 调 `super().__sklearn_tags__()` 拿到上层返回的 `Tags` dataclass，修改对应字段后返回。`BaseEstimator` 是 MRO 链最右侧，提供根默认值。例如 [`ClassifierMixin.__sklearn_tags__`](file:///workspace/sklearn/base.py#L561)：

```python
def __sklearn_tags__(self):
    tags = super().__sklearn_tags__()
    tags.estimator_type = "classifier"
    tags.target_tags.required = True
    tags.classifier_tags = ClassifierTags()
    return tags
```

这种"协作式继承"比 1.6 之前的 dict-based `_get_tags()` 更类型安全、更易静态分析，且向后兼容（旧 `_get_tags` 仍可被 `get_tags` 兼容路径访问）。

### 2.3 配图 2：Tags 协作继承流程图

```mermaid
flowchart TD
    Call["get_tags(est)"]
    Est["est.__sklearn_tags__()"]
    MRO["沿 MRO 链查找<br/>__sklearn_tags__"]
    Left["Mixin 层（左侧）<br/>例如 ClassifierMixin"]
    Mid["中间层<br/>例如 BaseDecisionTree"]
    Right["BaseEstimator<br/>（最右侧默认）"]
    Default["返回默认 Tags dataclass<br/>estimator_type=None<br/>requires_fit=True<br/>input_tags.two_d_array=True<br/>..."]
    Modify1["BaseDecisionTree.__sklearn_tags__<br/>修改 input_tags.sparse=True 等"]
    Modify2["ClassifierMixin.__sklearn_tags__<br/>设 estimator_type=classifier<br/>target_tags.required=True<br/>classifier_tags=ClassifierTags()"]
    Final["最终 Tags 实例"]

    Call --> Est
    Est --> MRO
    MRO --> Left
    Left --> Modify2
    Modify2 -- "super().__sklearn_tags__()" --> Mid
    Mid --> Modify1
    Modify1 -- "super().__sklearn_tags__()" --> Right
    Right --> Default
    Default --> Final
    Modify1 --> Final
    Modify2 --> Final
```

**图 2 说明**：`get_tags(est)` 调用 `est.__sklearn_tags__()`，从 MRO 链最左侧的 Mixin 开始，每层调 `super().__sklearn_tags__()` 拿到下层返回的 `Tags` dataclass，修改自己的字段后向上返回。最右侧的 `BaseEstimator` 提供默认值。最终返回的 `Tags` 实例包含了沿 MRO 链所有层的修改叠加。`check_estimator` 通用测试电池读取这些 tags 决定跑哪些子检查（例如 `tags.input_tags.sparse=False` 时跳过稀疏输入测试；`tags.classifier_tags.poor_score=True` 时跳过精度阈值断言）。

---

## 第三节：参数校验（声明式）

### 3.1 `_parameter_constraints` 约定

每个估计器在类体中声明 `_parameter_constraints: dict`，键是参数名，值是约束列表（任一约束满足即合法）。例如 [`BaseDecisionTree._parameter_constraints`](file:///workspace/sklearn/tree/_classes.py)（节选）：

```python
_parameter_constraints = {
    "max_depth": [Interval(Integral, 1, None, closed="left"), None],
    "min_samples_split": [Interval(Integral, 2, None, closed="neither")],
    "criterion": [StrOptions({"gini", "log_loss", "entropy"})],
    "splitter": [StrOptions({"best", "random"})],
    "random_state": ["random_state"],
}
```

### 3.2 校验机制

[`sklearn/utils/_param_validation.py`](file:///workspace/sklearn/utils/_param_validation.py) 提供：

- **`InvalidParameterError(ValueError, TypeError)`**（[第 20 行](file:///workspace/sklearn/utils/_param_validation.py#L20)）：双继承，向后兼容
- **`validate_parameter_constraints(parameter_constraints, params, caller_name)`**（[第 28 行](file:///workspace/sklearn/utils/_param_validation.py#L28)）：对每个参数，遍历其约束列表，任一满足即通过；否则抛 `InvalidParameterError`。`Hidden` 约束不会出现在用户错误消息中
- **`make_constraint(constraint)`**（[第 104 行](file:///workspace/sklearn/utils/_param_validation.py#L104)：按类型分派：
  - 字符串快捷约束：`"array-like"` / `"sparse matrix"` / `"random_state"` / `"boolean"` / `"verbose"` / `"cv_object"` / `"nan"`
  - `None` → `_NoneConstraint`
  - `type` → `_InstancesOf`
  - `Interval` / `StrOptions` / `Options` / `HasMethods` / `MissingValues` / `Hidden` → 自身
- **`validate_params(parameter_constraints, *, prefer_skip_nested_validation)`**（[第 150 行](file:///workspace/sklearn/utils/_param_validation.py#L150)）：装饰函数/方法，绑定参数到签名后校验，并把 `_skl_parameter_constraints` 附在函数上供测试内省

### 3.3 约束类型清单

| 约束类 | 行号 | 用途 |
|--------|------|------|
| `Interval(type, left, right, closed)` | [402](file:///workspace/sklearn/utils/_param_validation.py#L402) | 数值区间；`type ∈ {Integral, Real, RealNotInt}`，`closed ∈ {"left","right","both","neither"}` |
| `StrOptions(valid, deprecated=...)` | [385](file:///workspace/sklearn/utils/_param_validation.py#L385) | 字符串有限集（可标记子集为 deprecated） |
| `Options(type, valid, deprecated=...)` | [344](file:///workspace/sklearn/utils/_param_validation.py#L344) | 任意类型有限集 |
| `HasMethods(method_list)` | — | 估计器需具备指定方法 |
| `MissingValues(values)` | — | 缺失值集合（`np.nan` / `pd.NA` 等） |
| `Hidden(constraint)` | — | 包装器，隐藏内部约束不暴露给用户错误消息 |

### 3.4 配图 3：参数校验流程图

```mermaid
flowchart TD
    User["用户调用<br/>est.fit(X, y)"]
    Deco["@_fit_context 装饰器"]
    ValidateParams["est._validate_params()"]
    GetParams["est.get_params(deep=False)"]
    VPC["validate_parameter_constraints(<br/>_parameter_constraints, params, caller)"]
    Loop["遍历每个参数 p"]
    InnerLoop["遍历 p 的约束列表"]
    MakeConstraint["make_constraint(constraint)"]
    Check["约束.is_satisfied(value)?"]
    Pass1["任一约束满足<br/>参数 p 合法"]
    Fail["所有约束都不满足<br/>抛 InvalidParameterError"]
    Next["下一个参数"]
    Done["全部参数合法<br/>进入 fit 主体"]

    User --> Deco
    Deco --> ValidateParams
    ValidateParams --> GetParams
    GetParams --> VPC
    VPC --> Loop
    Loop --> InnerLoop
    InnerLoop --> MakeConstraint
    MakeConstraint --> Check
    Check -- "是" --> Pass1
    Pass1 -- "还有参数" --> Next
    Next --> Loop
    Pass1 -- "无更多参数" --> Done
    Check -- "否" --> InnerLoop
    InnerLoop -- "约束用尽" --> Fail
```

**图 3 说明**：参数校验由 `@_fit_context` 装饰器在 `fit` 入口自动触发，调用链：`fit` → `_validate_params` → `get_params(deep=False)` → `validate_parameter_constraints` → 双层循环（外层遍历参数、内层遍历约束）→ `make_constraint` 把约束对象转成可调用校验器 → `is_satisfied(value)` 测试。任一约束满足即参数合法；所有约束都不满足才抛 `InvalidParameterError`。`Hidden` 包装的约束不会出现在错误消息里——这用于隐藏内部约束（如 tree 的 `check_input`）不暴露给用户。

---

## 第四节：运行时数据校验与拟合状态

### 4.1 `sklearn/utils/validation.py` 重点函数

[`sklearn/utils/validation.py`](file:///workspace/sklearn/utils/validation.py) 是 sklearn 输入校验的核心，关键函数：

| 函数 | 用途 |
|------|------|
| `check_array(array, ...)` | 校验单个数组：dtype / 形状 / 稀疏 / NaN / finiteness |
| `check_X_y(X, y, ...)` | 同时校验 X 与 y，保证长度一致 |
| `check_random_state(seed)` | 把 None / int / RandomState 统一成 RandomState 实例 |
| `check_consistent_length(*arrays)` | 校验多个数组第一维一致 |
| `_check_feature_names_in(estimator, input_features, ...)` | 校验 `predict` 时特征名与 `feature_names_in_` 一致 |
| `_check_n_features(estimator, X, reset)` | 校验特征数与 `n_features_in_` 一致（reset=True 时记录） |
| `_check_sample_weight(sample_weight, X)` | 校验 sample_weight 形状与 dtype |
| `validate_data(estimator, X, y=None, ...)` | 新统一入口（1.13+），同时做特征名/特征数记录与校验 |
| `check_is_fitted(estimator, attributes=None, *, msg=None, all_or_any=all)` | 校验估计器已拟合 |
| `_is_fitted(estimator)` | 不抛错的版本，返回 bool |

### 4.2 `check_is_fitted` 机制

[`check_is_fitted`](file:///workspace/sklearn/utils/validation.py#L1637) 的逻辑：
1. 优先调 `estimator.__sklearn_is_fitted__()`（自定义协议，用于有状态的元估计器）
2. 否则，扫描 `vars(estimator)` 找以 `_` 结尾、不以 `__` 开头的属性
3. 若 `attributes` 参数指定，则只检查这些属性
4. 若 tags 的 `requires_fit=False` 且未传 `attributes`，直接通过（无状态估计器）
5. 找不到任何拟合属性时抛 `NotFittedError`（来自 [`sklearn/exceptions.py`](file:///workspace/sklearn/exceptions.py)），消息形如 `"This LogisticRegression instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."`

### 4.3 `n_features_in_` 与 `feature_names_in_` 一致性

`fit` 时调用 `validate_data(estimator, X, reset=True)`（或老式 `_check_n_features(..., reset=True)`）记录 `n_features_in_` 与 `feature_names_in_`；`predict` / `transform` 时调用 `validate_data(estimator, X, reset=False)` 校验：
- 特征数不一致 → `ValueError("X has N features, but Model is expecting M features")`
- 特征名不一致 → `ValueError("Feature names unseen at fit time: ...")` 或顺序错乱警告

这是 sklearn 防止"训练用 5 个特征、预测传 4 个"这类隐蔽 bug 的关键护栏。

### 4.4 配图 4：Estimator 生命周期时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant E as Estimator
    participant F as @_fit_context
    participant VP as _validate_params
    participant VD as validate_data
    participant T as 训练逻辑
    participant CIF as check_is_fitted

    U->>E: fit(X, y)
    E->>F: 进入 fit 装饰器
    F->>VP: _validate_params()
    VP-->>F: 通过 / InvalidParameterError
    F->>VD: validate_data(est, X, y, reset=True)
    VD-->>F: 校验通过, 记录 n_features_in_, feature_names_in_
    F->>T: 执行训练主体
    T->>E: 设置 coef_ / classes_ / ... 等拟合属性
    T-->>F: 返回 self
    F-->>E: fit 结束
    E-->>U: 返回 self

    U->>E: predict(X_new)
    E->>CIF: check_is_fitted()
    CIF-->>E: 通过 / NotFittedError
    E->>VD: validate_data(est, X_new, reset=False)
    VD-->>E: 特征数/名一致
    E->>T: 调用底层推断逻辑
    T-->>E: 返回预测结果
    E-->>U: 返回 y_pred
```

**图 4 说明**：估计器生命周期分两阶段。**fit 阶段**：`@_fit_context` 先做参数校验，再 `validate_data(reset=True)` 校验数据并记录 `n_features_in_` / `feature_names_in_`，然后进入训练主体设置拟合属性。**predict 阶段**：先 `check_is_fitted` 确保已拟合，再 `validate_data(reset=False)` 校验输入特征数与特征名是否与 fit 时一致，最后调用底层推断。这两阶段校验形成"构造合法 → 输入合法 → 状态合法 → 推断合法"的完整护栏链。

---

## 第五节：元数据路由（Metadata Routing）

### 5.1 解决的问题

考虑一个场景：`Pipeline` 由 `StandardScaler` + `LogisticRegression` 组成，用户想把 `sample_weight` 同时传给 `LogisticRegression.fit`，但不能传给 `StandardScaler.fit`（它不接受 `sample_weight`）。在 1.3 之前，这种"元数据如何在组合体中流转"需要元估计器硬编码。1.3 引入的 **Metadata Routing**（[`sklearn/utils/_metadata_requests.py`](file:///workspace/sklearn/utils/_metadata_requests.py)）将其抽象为通用机制。

### 5.2 核心概念

[`sklearn/utils/_metadata_requests.py`](file:///workspace/sklearn/utils/_metadata_requests.py) 模块开头（[第 1–95 行](file:///workspace/sklearn/utils/_metadata_requests.py#L1-L95)）有完整设计文档。核心概念：

- **SIMPLE_METHODS**（[第 116 行](file:///workspace/sklearn/utils/_metadata_requests.py#L116)）：`fit` / `partial_fit` / `predict` / `predict_proba` / `predict_log_proba` / `decision_function` / `score` / `split` / `transform` / `inverse_transform`
- **COMPOSITE_METHODS**（[第 132 行](file:///workspace/sklearn/utils/_metadata_requests.py#L132)）：`fit_transform` = `[fit, transform]`、`fit_predict` = `[fit, predict]`——不能直接设置，从简单方法派生
- **`MetadataRequest`**：消费者（直接接收 metadata 的估计器，如 `LogisticRegression`）。存为 `_metadata_request`，每个方法对应一个 `MethodMetadataRequest`
- **`MetadataRouter`**：路由者（元估计器，如 `Pipeline`）。映射 caller 方法 → callee 方法（用 `MethodMapping` / `MethodPair(caller, callee)` 命名元组列表），加上子估计器的 `MetadataRequest` / `MetadataRouter`
- **`process_routing(router, obj, method, **kwargs)`**：对齐 router 与 consumer 的请求，返回 `Bunch` 包含每个 callee 方法消费的 metadata

### 5.3 用户侧 API

启用：`set_config(enable_metadata_routing=True)`（默认 False，1.9 计划默认 True）。

消费者侧：`est.set_fit_request(sample_weight=True)` 表示"我希望从路由器接收 sample_weight"。`True` = 请求；`False` = 取消请求；`None` = 报错（用户传了但我不接收）；字符串 = 别名重命名。

路由者侧：实现 `get_metadata_routing()` 返回 `MetadataRouter`，描述"我的某个方法调用子估计器的哪个方法，并把哪些 metadata 透传"。

### 5.4 `alias` 语义

`MethodMapping.add_request(param, alias)` 的 `alias` 取值：
- `True`：请求该 metadata（消费者从父调用接收）
- `False`：取消请求
- `None`：若用户传入则报错
- 字符串：重命名（如父调用方传 `sample_weight`，子方接收为 `weights`）
- `UNUSED`：明确不消费，若传入会被静默丢弃
- `WARN`：传入则警告但丢弃

### 5.5 配图 5：Metadata Routing 数据流图

```mermaid
flowchart LR
    User["用户调用<br/>pipe.fit(X, y, sample_weight=sw)"]
    Enable["set_config(<br/>enable_metadata_routing=True)"]
    Router["pipe.get_metadata_routing()<br/>返回 MetadataRouter"]
    PR["process_routing(<br/>router, pipe, 'fit', sample_weight=sw)"]
    Mapping["MethodMapping<br/>pipe.fit -> scaler.fit<br/>pipe.fit -> clf.fit"]
    Scaler["StandardScaler<br/>set_fit_request(sample_weight=None)<br/>不接收 sample_weight"]
    CLF["LogisticRegression<br/>set_fit_request(sample_weight=True)<br/>接收 sample_weight"]
    Call1["scaler.fit(X)"]
    Call2["clf.fit(X_scaled, sample_weight=sw)"]

    User --> Enable
    Enable --> Router
    Router --> PR
    PR --> Mapping
    Mapping -- "scaler.fit" --> Scaler
    Mapping -- "clf.fit" --> CLF
    Scaler --> Call1
    CLF --> Call2
```

**图 5 说明**：用户在 `pipe.fit` 中传入 `sample_weight`，但路由由 `process_routing` 决定。`MetadataRouter` 内部用 `MethodMapping` 描述"我的 `fit` 调用子估计器的哪个方法"。`process_routing` 查每个子估计器的 `MetadataRequest`：`StandardScaler` 用 `set_fit_request(sample_weight=None)` 显式拒绝，`LogisticRegression` 用 `set_fit_request(sample_weight=True)` 请求接收。最终 `scaler.fit(X)` 不带 sample_weight，`clf.fit(X_scaled, sample_weight=sw)` 带上。这种"声明式路由"让元估计器不需要硬编码 metadata 流转逻辑。

---

## 第六节：DataFrame 输出与 `set_output`

### 6.1 解决的问题

1.2 之前，transformer 的 `transform` 永远返回 numpy 数组，用户无法在 Pipeline 中间看到 dataframe 列名。1.2 引入 `set_output(transform="pandas")`，1.4 加入 polars 支持。

### 6.2 实现机制

[`sklearn/utils/_set_output.py`](file:///workspace/sklearn/utils/_set_output.py) 的设计：

- **`ContainerAdapterProtocol`**（[第 26 行](file:///workspace/sklearn/utils/_set_output.py#L26)，`@runtime_checkable Protocol`）：定义 `create_container` / `is_supported_container` / `rename_columns` / `hstack`
- **`PandasAdapter`**（[第 103 行](file:///workspace/sklearn/utils/_set_output.py#L103)）与 **`PolarsAdapter`**（[第 144 行](file:///workspace/sklearn/utils/_set_output.py#L144)）：两个具体适配器
- **`ContainerAdaptersManager`**（[第 175 行](file:///workspace/sklearn/utils/_set_output.py#L175)）：注册适配器；`ADAPTERS_MANAGER` 单例（[第 187 行](file:///workspace/sklearn/utils/_set_output.py#L187)）注册了 pandas + polars
- **`_get_output_config(method, estimator)`**（[第 219 行](file:///workspace/sklearn/utils/_set_output.py#L219)）：合并全局 `get_config()[f"{method}_output"]` 与估计器级 `_sklearn_output_config`，估计器级覆盖全局
- **`_wrap_data_with_container`**（[第 254 行](file:///workspace/sklearn/utils/_set_output.py#L254)）：若 config 不是 "default" 且估计器配置为 auto-wrap，调 `estimator.get_feature_names_out()` + `adapter.create_container(...)`；稀疏输出不会被包装
- **`_SetOutputMixin.__init_subclass__(cls, auto_wrap_output_keys=("transform",), **kwargs)`**（[第 354 行](file:///workspace/sklearn/utils/_set_output.py#L354)）：在子类创建时，遍历 `method_to_key = {"transform": "transform", "fit_transform": "transform"}`，对直接定义在 `cls` 上的方法（不是继承的）用 `_wrap_method_output` 包裹
- **`set_output(self, *, transform=None)`**（[第 386 行](file:///workspace/sklearn/utils/_set_output.py#L386)）：用 `@available_if(_auto_wrap_is_configured)` 条件暴露——仅当类有 `get_feature_names_out` 且 `"transform"` 在 auto-wrap keys 中时才存在；存储到 `self._sklearn_output_config["transform"]`
- **`_safe_set_output(estimator, *, transform=None)`**（[第 422 行](file:///workspace/sklearn/utils/_set_output.py#L422)）：元估计器用它向子估计器传播配置

### 6.3 配图 6：`set_output` 工作机制图

```mermaid
flowchart TD
    ClassDef["类定义<br/>class MyTransformer(TransformerMixin, BaseEstimator)"]
    InitSub["__init_subclass__ 触发<br/>auto_wrap_output_keys=('transform',)"]
    Wrap["_wrap_method_output 包裹<br/>transform / fit_transform"]
    Instance["实例化<br/>myt = MyTransformer()"]
    SetOutput["myt.set_output(transform='pandas')<br/>写入 _sklearn_output_config"]
    Fit["myt.fit(X)"]
    Transform["myt.transform(X)<br/>进入包裹后的方法"]
    Config["_get_output_config('transform', myt)<br/>合并全局 + 估计器级"]
    Default["config == 'default'?"]
    Raw["返回原始 numpy 数组"]
    Wrap2["_wrap_data_with_container<br/>调 get_feature_names_out()<br/>调 PandasAdapter.create_container()"]
    DF["返回 pandas.DataFrame"]

    ClassDef --> InitSub
    InitSub --> Wrap
    Wrap --> Instance
    Instance --> SetOutput
    Instance --> Fit
    Fit --> Transform
    Transform --> Config
    Config --> Default
    Default -- "是" --> Raw
    Default -- "否" --> Wrap2
    Wrap2 --> DF
```

**图 6 说明**：`set_output` 的精髓在于 `__init_subclass__`——它在**类创建时**就把 `transform` / `fit_transform` 方法用 `_wrap_method_output` 包裹一层，原方法逻辑不变。运行时调用 `transform`，包裹层先执行原方法得到 numpy 数组，再用 `_get_output_config` 合并全局配置与估计器级配置（`set_output` 写入的 `_sklearn_output_config`），若不是 "default" 则调 `_wrap_data_with_container` 包装。包装过程：先调 `get_feature_names_out()` 拿列名，再调对应 adapter 的 `create_container` 生成 DataFrame。稀疏输出不会被包装（pandas/polars 对稀疏支持有限，避免误用）。

---

## 第七节：Pipeline 与 ColumnTransformer

### 7.1 `Pipeline`

[`Pipeline`](file:///workspace/sklearn/pipeline.py#L93) 是元估计器的典型代表：

```python
class Pipeline(CallbackSupportMixin, _BaseComposition):
    _parameter_constraints = {
        "steps": [list],
        "transform_input": [list],
        "memory": [None, str, HasMethods("cache")],
        "verbose": ["boolean"],
    }
```

关键参数：
- `steps`：`(name, estimator)` 元组列表
- `transform_input`（1.10 新增）：需要被上游步骤 transform 的 metadata 参数名列表（默认 `("X_val",)`），用于"中间步需要未变换的验证集"场景（如 early stopping）
- `memory`：joblib 缓存目录，缓存已拟合的 transformer
- `verbose`

`Pipeline` 通过 `_final_estimator_has(attr)` + `available_if` 动态暴露 final estimator 的方法：只有当 final estimator 有 `predict` 时，`Pipeline.predict` 才存在。这让 `Pipeline(scaler, classifier)` 有 `predict` / `predict_proba`，但 `Pipeline(scaler, pca)` 只有 `transform`。

`get_params` / `set_params` 委托给 [`_BaseComposition._get_params("steps", ...)`](file:///workspace/sklearn/utils/metaestimators.py) / `_set_params("steps", ...)`，处理 `__` 嵌套语法。`set_output(transform=...)` 通过 `_safe_set_output` 传播到所有步骤。

### 7.2 `ColumnTransformer`

[`ColumnTransformer`](file:///workspace/sklearn/compose/_column_transformer.py#L64) 处理异构数据：

```python
class ColumnTransformer(TransformerMixin, _BaseComposition):
    _parameter_constraints = {
        "transformers": [list],
        "remainder": [StrOptions({"drop", "passthrough"}), HasMethods("fit"), "nan"],
        ...
    }
```

- `transformers`：`(name, transformer, columns)` 三元组列表；`columns` 可以是列名/列索引/切片/`make_column_selector` 可调用对象
- `"drop"` / `"passthrough"` 特殊值
- `remainder`：未指定列的处理（`"drop"` / `"passthrough"` / 估计器）
- `sparse_threshold`（默认 0.3）：控制稀疏 vs 稠密堆叠
- `verbose_feature_names_out`（True/False/可调用/格式串）：控制 `get_feature_names_out` 前缀
- 用 `narwhals.stable.v2 as nw` 抽象 dataframe 后端，同时支持 pandas/polars

实现上用 `Parallel` / `delayed` 并行拟合各 transformer，再 `_hstack` 堆叠。

### 7.3 `_BaseComposition` 与 `available_if`

[`sklearn/utils/metaestimators.py`](file:///workspace/sklearn/utils/metaestimators.py) 提供：
- **`_BaseComposition`**：处理 `steps` / `transformers` 列表型参数的 `__` 嵌套 get/set
- **`available_if(check)`**：描述符，让方法在 `check(self)` 返回 False 时抛 `AttributeError`，从而 `hasattr(pipeline, "predict")` 能正确反映 final estimator 能力

### 7.4 配图 7：Pipeline 内部结构图

```mermaid
flowchart TD
    subgraph Pipe["Pipeline"]
        Steps["steps = [(name0, est0), (name1, est1), ..., (nameN, final_est)]"]
    end

    Fit["pipe.fit(X, y)"]
    Ft0["est0.fit_transform(X, y)"]
    X0["X0 = transformed"]
    Ft1["est1.fit_transform(X0, y)"]
    X1["X1 = transformed"]
    FtN["final_est.fit(XN-1, y)"]
    Self["返回 self"]

    Predict["pipe.predict(X_new)"]
    Tr0["est0.transform(X_new)"]
    Y0["X0_new"]
    Tr1["est1.transform(X0_new)"]
    Y1["X1_new"]
    PrN["final_est.predict(XN-1_new)"]
    Out["返回 y_pred"]

    Fit --> Ft0 --> X0 --> Ft1 --> X1 --> FtN --> Self
    Predict --> Tr0 --> Y0 --> Tr1 --> Y1 --> PrN --> Out
```

**图 7 说明**：`Pipeline` 的 `fit` 是顺序的 `fit_transform` 链——每一步接收上一步的输出作为输入，最后一步调 `fit`（不是 `fit_transform`）。`predict` 同样顺序 `transform` 直到 final estimator，再调 final estimator 的 `predict`。`transform_input`（1.10）解决了一个特殊场景：当中间步需要"未变换的验证集"（如 `HistGradientBoostingClassifier` 的 early stopping 需要原始 `X_val`），可以指定参数名让 Pipeline 把这些参数也通过上游步骤 transform。

---

## 第八节：模型选择层

### 8.1 `_split.py`：CV 切分器

[`sklearn/model_selection/_split.py`](file:///workspace/sklearn/model_selection/_split.py) 定义所有切分器，基类 [`BaseCrossValidator`](file:///workspace/sklearn/model_selection/_split.py#L104)：

```python
class BaseCrossValidator(_MetadataRequester, metaclass=ABCMeta):
    def split(self, X, y=None, groups=None):
        ...
    def get_n_splits(self, X=None, y=None, groups=None):
        ...
    @abstractmethod
    def _iter_test_masks(self, X, y=None, groups=None):
        ...
```

具体切分器（14+ 类）：

| 切分器 | 特点 |
|--------|------|
| `KFold` | K 折 |
| `StratifiedKFold` | 分层 K 折（保持类别比例） |
| `GroupKFold` | 按组分（同组不跨折） |
| `StratifiedGroupKFold` | 分层 + 分组 |
| `RepeatedKFold` / `RepeatedStratifiedKFold` | 重复 K 折 |
| `LeaveOneOut` / `LeavePOut` | 留一 / 留 P |
| `LeaveOneGroupOut` / `LeavePGroupsOut` | 按组留一 / 留 P |
| `PredefinedSplit` | 预定义切分 |
| `ShuffleSplit` / `StratifiedShuffleSplit` / `GroupShuffleSplit` | 随机切分 |
| `TimeSeriesSplit` | 时序切分（保留时间顺序） |

辅助 mixin：
- `_UnsupportedGroupCVMixin`：对不支持 group 的切分器，若用户传 groups 则警告
- `GroupsConsumerMixin`：通过 `__metadata_request__split = {"groups": True}` 自动请求 groups

便利函数：`check_cv(cv)` 把 int / None / 切分器实例统一成切分器；`train_test_split` 是 `ShuffleSplit` 的单次包装。

### 8.2 `_validation.py`：交叉验证评分

[`sklearn/model_selection/_validation.py`](file:///workspace/sklearn/model_selection/_validation.py) 提供：

- `cross_val_score(estimator, X, y=None, ...)`：返回每折分数数组
- `cross_validate(...)`：支持 multimetric、返回训练时间、训练分数等
- `cross_val_predict(...)`：返回每折预测拼接
- `learning_curve(...)`：随训练样本数变化的训练/验证分数
- `validation_curve(...)`：随某超参变化的训练/验证分数
- `permutation_test_score(...)`：置换检验

核心内部函数 `_fit_and_score(estimator, X, y, scorer, train, test, ...)`：在单折上做 `clone(estimator).fit(X_train, y_train)` → `scorer(estimator, X_test, y_test)`，处理 fit 失败、verbose、返回时间统计。`_safe_split(estimator, X, y, indices, ...)` 处理 `pairwise` tag——若 `tags.input_tags.pairwise=True`，X 是预计算核矩阵，要同时切行列（`X[np.ix_(indices, indices)]`）。并行通过 joblib `Parallel` / `delayed`。

### 8.3 `_search.py`：超参搜索

[`sklearn/model_selection/_search.py`](file:///workspace/sklearn/model_selection/_search.py)：
- `ParameterGrid`：枚举网格的可迭代对象
- `ParameterSampler`：从分布采样的可迭代对象
- `GridSearchCV(estimator, param_grid, ...)`：网格搜索 + CV 评估
- `RandomizedSearchCV(estimator, param_distributions, ...)`：随机搜索 + CV 评估

两者都继承 `MetaEstimatorMixin, BaseEstimator, CallbackSupportMixin`，支持 multimetric scoring（`scoring=["accuracy", "f1"]`）、`refit` 可调用、`n_jobs` 并行、`return_train_score`、metadata routing。

### 8.4 `_classification_threshold.py`

[`sklearn/model_selection/_classification_threshold.py`](file:///workspace/sklearn/model_selection/_classification_threshold.py)：
- `FixedThresholdClassifier(estimator, threshold=0.5)`：固定阈值
- `TunedThresholdClassifierCV(estimator, ...)`：在 CV 上调阈值优化某个 cost-sensitive metric

### 8.5 配图 8：CV 切分与评分流程图

```mermaid
flowchart TD
    Call["cross_validate(est, X, y, cv=5)"]
    CheckCV["check_cv(5)<br/>返回 StratifiedKFold(n_splits=5)"]
    Iter["迭代 split(X, y)<br/>yield (train_idx, test_idx) 5 次"]
    Par["joblib.Parallel(n_jobs)<br/>对每折 delayed(_fit_and_score)"]
    FS["_fit_and_score(est, X, y, scorer,<br/>train_idx, test_idx)"]
    Clone["clone(est)"]
    SafeSplit["_safe_split(est, X, y, train_idx)<br/>处理 pairwise tag"]
    Fit["clone_est.fit(X_train, y_train)"]
    Score["scorer(clone_est, X_test, y_test)"]
    FoldResult["单折结果<br/>{score, fit_time, score_time}"]
    Agg["_aggregate_score_dicts<br/>聚合 5 折结果"]
    Final["返回 Bunch<br/>test_score, fit_time, ..."]

    Call --> CheckCV
    CheckCV --> Iter
    Iter --> Par
    Par --> FS
    FS --> Clone
    Clone --> SafeSplit
    SafeSplit --> Fit
    Fit --> Score
    Score --> FoldResult
    FoldResult --> Agg
    Agg --> Final
```

**图 8 说明**：`cross_validate` 调 `check_cv` 把 cv 参数统一成切分器，迭代切分器产生 `(train_idx, test_idx)` 对（5 折就 5 对）。每对通过 joblib `Parallel` 并行调用 `_fit_and_score`：先 `clone(est)`（保证每折独立），`_safe_split` 切出训练/测试子集（`pairwise=True` 时还要切 X 的列），`fit` 后用 `scorer` 评分。所有折的结果聚合后返回 `Bunch`。`pairwise` tag 在这一步发挥作用——预计算核矩阵的估计器（如 `SVC(kernel="precomputed")`）需要同时切行列，否则切错维度。

---

## 使用指南与案例

### 案例 1：声明式参数校验

```python
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils._param_validation import Interval
from numbers import Real
from sklearn.utils.validation import check_array, check_is_fitted
import numpy as np

class LinearRegressor(BaseEstimator, RegressorMixin):
    _parameter_constraints = {
        "alpha": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        self._validate_params()  # 显式触发参数校验
        X = check_array(X)
        self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return X @ self.coef_

# 触发 InvalidParameterError
try:
    LinearRegressor(alpha=-1.0).fit([[1]], [1])
except Exception as e:
    print(type(e).__name__, e)
# InvalidParameterError: The 'alpha' parameter of LinearRegressor must be ...
```

### 案例 2：Tags 关闭 `requires_fit`

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array

class StatelessScaler(TransformerMixin, BaseEstimator):
    """无状态 transformer：fit 只记录特征数，不做任何计算。"""

    def fit(self, X, y=None):
        X = check_array(X)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X / 100.0

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.requires_fit = False  # 声明无需 fit
        return tags

# 演示 requires_fit=False 的效果
from sklearn.utils import get_tags
t = StatelessScaler()
print("requires_fit:", get_tags(t).requires_fit)  # False
```

### 案例 3：Metadata Routing

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.config import set_config

set_config(enable_metadata_routing=True)

X, y = make_classification(n_samples=200, random_state=42)
sample_weight = ...  # 自定义样本权重

scaler = StandardScaler().set_fit_request(sample_weight=None)   # 拒绝
clf = LogisticRegression().set_fit_request(sample_weight=True)  # 接收

pipe = Pipeline([("scaler", scaler), ("clf", clf)])
# pipe.fit 会把 sample_weight 传给 clf，但不传给 scaler
pipe.fit(X, y, sample_weight=sample_weight)
```

### 案例 4：`set_output` 输出 pandas

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.datasets import fetch_openml

X, _ = fetch_openml("titanic", version=1, as_frame=True, return_X_y=True)
X = X[["age", "fare", "sex", "embarked"]].dropna()

ct = ColumnTransformer([
    ("num", StandardScaler(), ["age", "fare"]),
    ("cat", OneHotEncoder(), ["sex", "embarked"]),
]).set_output(transform="pandas")

Xt = ct.fit_transform(X)
print(type(Xt))       # <class 'pandas.DataFrame'>
print(Xt.columns[:5]) # 带列名前缀 'num__age', 'num__fare', 'cat__sex_female', ...
```

### 案例 5：`GridSearchCV`

```python
from sklearn.datasets import make_classification
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

X, y = make_classification(n_samples=500, n_features=10, random_state=42)
param_grid = {"C": [0.1, 1, 10], "gamma": ["scale", "auto", 0.01]}
gs = GridSearchCV(SVC(), param_grid, cv=5, scoring="accuracy", n_jobs=2)
gs.fit(X, y)
print("best params:", gs.best_params_)
print("best score:", gs.best_score_)
print("cv_results_ keys:", list(gs.cv_results_.keys())[:5])
```

> 阅读完本篇后，建议继续阅读第 3 篇《实现细节与性能优化》，那里会展开上述契约在 Cython 层如何被高效实现，包括决策树构建、SGD 训练循环、KMeans 三角不等式加速、直方图梯度提升等。

---

## 总结

回到开篇综述的问题——**这些"约定"具体是什么？它们如何在代码中被强制？** 答案可以凝练为：

sklearn 的 API 契约是一套由 **8 块拼图** 组成的体系，共同充当"宪法"：
1. **`BaseEstimator` + Mixin 体系**（[`base.py`](file:///workspace/sklearn/base.py)）提供参数管理与类型标记，所有估计器必须继承
2. **Tags 系统**（[`_tags.py`](file:///workspace/sklearn/utils/_tags.py)）用 `@dataclass` 协作式继承向通用测试与元估计器广告能力
3. **声明式参数校验**（[`_param_validation.py`](file:///workspace/sklearn/utils/_param_validation.py)）用 `_parameter_constraints` 类属性 + `validate_parameter_constraints` 在 `fit` 入口拦截非法参数
4. **运行时数据校验**（[`validation.py`](file:///workspace/sklearn/utils/validation.py)）用 `validate_data` / `check_is_fitted` 保证输入合法与状态合法
5. **Metadata Routing**（[`_metadata_requests.py`](file:///workspace/sklearn/utils/_metadata_requests.py)）用 `MetadataRequest` / `MetadataRouter` / `process_routing` 让元数据在组合体中正确流转
6. **`set_output` / `_SetOutputMixin`**（[`_set_output.py`](file:///workspace/sklearn/utils/_set_output.py)）用 `__init_subclass__` + `ContainerAdapterProtocol` 让 transformer 输出 pandas/polars DataFrame
7. **Pipeline / ColumnTransformer / `_BaseComposition`**（[`pipeline.py`](file:///workspace/sklearn/pipeline.py) / [`compose/_column_transformer.py`](file:///workspace/sklearn/compose/_column_transformer.py)）用 `__` 嵌套参数语法 + `available_if` 描述符实现可组合性
8. **模型选择层**（[`model_selection/`](file:///workspace/sklearn/model_selection/)）用 `BaseCrossValidator` + `_fit_and_score` + `_safe_split` 把 CV 与超参搜索泛化为对任意 `BaseEstimator` 的操作

这 8 块拼图的共同特点是：**完全建立在前篇所述"约定优于继承"之上**。它们不依赖具体算法，只依赖 `BaseEstimator` 协议。任何遵循协议的第三方估计器——无论是 sklearn 自带的 `LogisticRegression`，还是用户自定义的 `MyAwesomeClassifier`——都能被 `Pipeline` 串联、被 `GridSearchCV` 搜索、被 `cross_validate` 评估、被 `set_output` 包装。这就是 sklearn 生态可扩展性的根本来源。

第 3 篇将回答：上述契约在底层如何被高效实现？决策树的 `fit` 在 Cython 里是怎么跑的？SGD 的训练循环如何用 tempita 模板生成 float32/float64 特化版本？KMeans 的 Elkan 变体如何用三角不等式剪枝？这些是契约之下的"性能内核"。

---

## Mermaid 自检

本篇使用 8 张 mermaid 图，逐一核对语法：

### 图 1：类继承关系图

**原写法**（节选）：
```mermaid
classDiagram
    BaseEstimator <|-- ClassifierMixin
    ...
    class BaseEstimator {
        +get_params(deep)
        +set_params(**params)
    }
```
**核对结论**：✅ 通过。`classDiagram` 声明正确；继承箭头 `<|--` 语法正确（注意 sklearn 的 Mixin 实际上是"Mixin 在左、BaseEstimator 在右"的 MRO 约定，图中简化为继承关系）；`class ClassName { +method() }` 的成员声明语法正确，`+` 表示 public。

### 图 2：Tags 协作继承流程图

**原写法**（节选）：
```mermaid
flowchart TD
    Call["get_tags(est)"]
    ...
    Modify2 -- "super().__sklearn_tags__()" --> Mid
```
**核对结论**：✅ 通过。`flowchart TD` 正确；带标签的箭头 `-- "..." -->` 语法正确；标签文本含 `__` / `()` / `.` 的均用引号包裹；节点文本含中文与空格的均用引号包裹。

### 图 3：参数校验流程图

**原写法**（节选）：
```mermaid
flowchart TD
    ...
    VPC["validate_parameter_constraints(<br/>_parameter_constraints, params, caller)"]
    ...
    Check -- "是" --> Pass1
```
**核对结论**：✅ 通过。节点文本含 `(` `)` `,` 的用 `["..."]` 引号包裹且方括号闭合；带标签箭头 `-- "是" -->` 语法正确；多个出边/入边无歧义。

### 图 4：Estimator 生命周期时序图

**原写法**（节选）：
```mermaid
sequenceDiagram
    participant U as 用户
    participant E as Estimator
    ...
    U->>E: fit(X, y)
    E->>F: 进入 fit 装饰器
    F-->>F: 通过 / InvalidParameterError
```
**核对结论**：✅ 通过。`sequenceDiagram` 声明正确；`participant U as 用户` 别名语法正确；实线箭头 `->>` 与虚线返回 `-->>` 语法正确；消息文本含 `/` 与空格的无需引号（sequenceDiagram 的消息文本是自由格式，到行尾结束）。

### 图 5：Metadata Routing 数据流图

**原写法**（节选）：
```mermaid
flowchart LR
    ...
    Mapping -- "scaler.fit" --> Scaler
    Mapping -- "clf.fit" --> CLF
```
**核对结论**：✅ 通过。`flowchart LR` 正确；带标签箭头语法正确；同一源节点 `Mapping` 有两个出边标签不同，合法。

### 图 6：`set_output` 工作机制图

**原写法**（节选）：
```mermaid
flowchart TD
    ...
    Default["config == 'default'?"]
    ...
    Default -- "是" --> Raw
    Default -- "否" --> Wrap2
```
**核对结论**：✅ 通过。节点文本 `["config == 'default'?"]` 含单引号与 `==` 与 `?`，用双引号包裹的方括号节点合法（内层单引号无需转义）；分支箭头标签 `"是"` / `"否"` 简洁。

### 图 7：Pipeline 内部结构图

**原写法**（节选）：
```mermaid
flowchart TD
    subgraph Pipe["Pipeline"]
        Steps["steps = [(name0, est0), (name1, est1), ..., (nameN, final_est)]"]
    end
    ...
    Fit --> Ft0 --> X0 --> Ft1 --> X1 --> FtN --> Self
```
**核对结论**：✅ 通过。`subgraph Pipe["Pipeline"]` 配对 `end`；节点文本 `["steps = [(name0, est0), ...]"]` 含方括号、圆括号、逗号、等号，用双引号包裹的方括号节点合法（内层方括号无需转义）；链式箭头 `A --> B --> C --> D` 语法正确。

### 图 8：CV 切分与评分流程图

**原写法**（节选）：
```mermaid
flowchart TD
    ...
    Par["joblib.Parallel(n_jobs)<br/>对每折 delayed(_fit_and_score)"]
    ...
    FS["_fit_and_score(est, X, y, scorer,<br/>train_idx, test_idx)"]
```
**核对结论**：✅ 通过。节点文本含 `<br/>` 换行、`()`、`,` 的均用引号包裹且方括号闭合；流程逻辑清晰。

**自检总结**：本篇 8 张图，图 1 用 `classDiagram`、图 4 用 `sequenceDiagram`、其余 6 张用 `flowchart`，全部语法正确，无需修正。所有图遵守：节点 id 唯一且不含特殊字符；含特殊字符的节点文本用 `["..."]` 引号包裹且方括号闭合；`subgraph`/`end` 配对；箭头方向与标签语法正确；不同图类型（classDiagram / sequenceDiagram / flowchart）的专属语法使用得当。

---

> **AI 协作披露**：本系列文档由 AI 协助撰写，尚未经人工审阅。代码分析基于 scikit-learn `1.10.dev0` 源码，所有文件路径与行号引用均指向 `/workspace` 下的真实文件。
