# 03 · 核心 API 协议：BaseEstimator + Mixin + Pipeline

> 本篇对应源码：[base.py](file:///workspace/sklearn/base.py) / [pipeline.py](file:///workspace/sklearn/pipeline.py) / [metaestimators.py](file:///workspace/sklearn/utils/metaestimators.py) / [_available_if.py](file:///workspace/sklearn/utils/_available_if.py)

---

## 一、本篇导读（总）

scikit-learn 之所以能以「一行 `fit`、一行 `predict`」的极简 API 统领上百种算法，靠的不是某个超级类，而是一套**协议优先（protocol-first）**的设计：所有算法都遵守同一份 `fit` / `predict` / `transform` 契约，差异被收敛到 Mixin 组合与 Tags 标签里，再由 `Pipeline` 把多个遵守协议的积木块串成一条流水线。

![搭积木隐喻](images/03_building_blocks.png)

*图 3-1：搭积木隐喻——`BaseEstimator` 是地基积木，各 `Mixin` 是带不同接口的功能积木，`Pipeline` 是把它们串成流水线的连接件*

### 核心结论速览

1. **三大协议方法**：`fit(X, y)` 训练并返回 `self`；`predict(X)` 输出预测；`transform(X)` 输出变换后的数据。三者构成估计器、预测器、转换器的最小契约。
2. **Mixin 组合而非深继承**：能力通过 `ClassifierMixin` / `RegressorMixin` / `TransformerMixin` 等横向拼装，每个 Mixin 只注入一个 `score` 或 `fit_transform` 等约定方法并设置对应 Tags。
3. **MRO 顺序硬约束**：自定义估计器必须写成 `class Foo(ClassifierMixin, BaseEstimator)`，Mixin 在左、`BaseEstimator` 在右，否则 `super().__sklearn_tags__()` 链断裂、Tags 错乱。
4. **Pipeline 顺序执行**：中间步骤必须是转换器（实现 `fit` + `transform`），最终步骤只需 `fit`；`predict` / `transform` / `predict_proba` 等方法通过 `available_if` 条件暴露——只有最终估计器实现了对应方法时 Pipeline 才「拥有」该方法。
5. **嵌套参数语法**：`<component>__<param>` 双下划线语法由 `get_params(deep=True)` 递归展开、由 `set_params(**params)` 分组下发，是 `GridSearchCV` 调参 Pipeline 内部参数的基石。
6. **clone 只拷参数不拷数据**：`clone()` 通过 `get_params(deep=False)` 取参数、再 `__init__` 重构出未拟合的新对象，是实现交叉验证「每折独立」的关键。

---

## 二、BaseEstimator 源码精读（分）

`BaseEstimator` 定义于 [base.py:165](file:///workspace/sklearn/base.py#L165)，是整个 scikit-learn 估计器体系的根类。它本身不实现任何 `fit` / `predict`，只提供参数管理、序列化、克隆、标签、验证这五类基础设施。

```python
class BaseEstimator(ReprHTMLMixin, _HTMLDocumentationLinkMixin, _MetadataRequester):
```

注意它的基类是三个「展示/路由」辅助类，而不是 `object`——这解释了为什么 `super().__sklearn_tags__()` 在多继承链中能正确转发。

### 2.1 `_get_param_names`：反射 `__init__` 签名

这是整个参数管理体系的反射入口，位于 [base.py:218](file:///workspace/sklearn/base.py#L218)：

```python
@classmethod
def _get_param_names(cls):
    init = cls.__init__
    if init is object.__init__:
        return []
    init_signature = inspect.signature(init)
    parameters = [
        p for p in init_signature.parameters.values()
        if p.name != "self" and p.kind != p.VAR_KEYWORD
    ]
    for p in parameters:
        if p.kind == p.VAR_POSITIONAL:
            raise RuntimeError("scikit-learn estimators should always "
                "specify their parameters in the signature of their __init__ ...")
    return sorted([p.name for p in parameters])
```

核心逻辑有三点：

- 用 `inspect.signature` 反射 `__init__`，过滤掉 `self` 和 `**kwargs`（`VAR_KEYWORD`）。
- 显式拒绝 `*args`（`VAR_POSITIONAL`），抛 `RuntimeError`——这就是 scikit-learn 估计器 `__init__` 必须全部用显式关键字参数的硬性约束来源。
- 返回排序后的参数名列表，排序是为了保证 `get_params()` 输出顺序稳定。

这条规则也意味着：估计器的 `__init__` 必须把每个参数原样赋给同名属性（`self.param = param`），不能做任何变换，否则 `get_params` 取到的值与构造时不一致，`clone` 的健全性检查会失败。

### 2.2 `get_params(deep=True)` / `set_params(**params)`：嵌套参数语法

`get_params` 位于 [base.py:248](file:///workspace/sklearn/base.py#L248)，`set_params` 位于 [base.py:400](file:///workspace/sklearn/base.py#L400)。两者共同支撑 `<component>__<param>` 双下划线语法。

`get_params` 的递归展开逻辑：

```python
def get_params(self, deep=True):
    out = dict()
    for key in self._get_param_names():
        value = getattr(self, key)
        if deep and hasattr(value, "get_params") and not isinstance(value, type):
            deep_items = value.get_params().items()
            out.update((key + "__" + k, val) for k, val in deep_items)
        out[key] = value
    return out
```

当 `deep=True` 时，对每个本身就是估计器的参数，递归调用其 `get_params()`，并用 `key + "__" + k` 拼接出扁平化的键。例如 `Pipeline(steps=[('svc', SVC(C=1.0))])` 会被展开为 `{'steps': [...], 'svc__C': 1.0, 'svc__kernel': 'rbf', ...}`。这就是 `GridSearchCV(param_grid={'svc__C': [0.1, 1, 10]})` 能精准调到内部 SVC 的 C 参数的原理。

`set_params` 的分组下发逻辑（[base.py:400](file:///workspace/sklearn/base.py#L400)）：

```python
def set_params(self, **params):
    if not params:
        return self
    valid_params = self.get_params(deep=True)
    nested_params = defaultdict(dict)  # grouped by prefix
    for key, value in params.items():
        key, delim, sub_key = key.partition("__")
        if key not in valid_params:
            raise ValueError(f"Invalid parameter {key!r} ...")
        if delim:
            nested_params[key][sub_key] = value
        else:
            setattr(self, key, value)
            valid_params[key] = value
    for key, sub_params in nested_params.items():
        valid_params[key].set_params(**sub_params)
    return self
```

关键在于 `str.partition("__")` 把 `svc__C` 拆成 `("svc", "__", "C")`：有分隔符则归入 `nested_params["svc"]["C"]`，没有则直接 `setattr`。最后对每个前缀一次性调用子估计器的 `set_params(**sub_params)`，实现嵌套下发。这种「先收集再下发」的设计避免了同一子估计器被多次 `set_params`。

### 2.3 `__getstate__` / `__setstate__`：pickle 版本兼容

位于 [base.py:499](file:///workspace/sklearn/base.py#L499) 与 [base.py:521](file:///workspace/sklearn/base.py#L521)。scikit-learn 估计器在不同版本间 pickle 可能不兼容，因此序列化时记录版本号、反序列化时校验：

```python
def __getstate__(self):
    if getattr(self, "__slots__", None):
        raise TypeError("You cannot use `__slots__` in objects inheriting from `BaseEstimator`.")
    ...
    if type(self).__module__.startswith("sklearn."):
        return dict(state.items(), _sklearn_version=__version__)
    else:
        return state

def __setstate__(self, state):
    if type(self).__module__.startswith("sklearn."):
        pickle_version = state.pop("_sklearn_version", "pre-0.18")
        if pickle_version != __version__:
            warnings.warn(InconsistentVersionWarning(
                estimator_name=self.__class__.__name__,
                current_sklearn_version=__version__,
                original_sklearn_version=pickle_version,
            ))
    ...
```

要点：

- **禁止 `__slots__`**：`BaseEstimator` 依赖 `__dict__` 存储拟合属性，`__slots__` 会破坏这一机制，因此直接抛 `TypeError`。
- **仅对 `sklearn.` 命名空间注入版本号**：第三方继承 `BaseEstimator` 的估计器不会被注入 `_sklearn_version`，避免误报。
- **`pre-0.18` 兜底**：老版本 pickle 没有版本字段，统一视为 `pre-0.18`。
- 触发 `InconsistentVersionWarning` 只是告警不阻断，因为多数情况下跨小版本 pickle 仍可用。

`__setstate__` 还兼容 Python 3.11+ 的行为变化：空实例的 `super().__getstate__()` 可能返回 `None`，此时回退到 `self.__dict__.copy()`。

### 2.4 `__sklearn_clone__` / `clone()`：深拷贝参数但不复制数据

`clone` 函数位于 [base.py:46](file:///workspace/sklearn/base.py#L46)，`BaseEstimator.__sklearn_clone__` 位于 [base.py:444](file:///workspace/sklearn/base.py#L444)，实际工作由 `_clone_parametrized`（[base.py:100](file:///workspace/sklearn/base.py#L100)）完成。

```python
def clone(estimator, *, safe=True):
    if hasattr(estimator, "__sklearn_clone__") and not inspect.isclass(estimator):
        return estimator.__sklearn_clone__()
    return _clone_parametrized(estimator, safe=safe)
```

自 1.3 起，`clone` 优先委托给 `estimator.__sklearn_clone__()`，允许自定义估计器覆盖克隆行为。默认实现 `_clone_parametrized` 的核心步骤：

1. 递归处理容器：`dict` / `list` / `tuple` / `set` / `frozenset` 逐元素 `clone`（[base.py:104-107](file:///workspace/sklearn/base.py#L104)）。
2. 取 `get_params(deep=False)` 拿到顶层参数，对每个参数再 `clone(param, safe=False)`（[base.py:127-129](file:///workspace/sklearn/base.py#L127)）——这就是「深拷贝参数」的体现：嵌套估计器也被克隆。
3. 用 `klass(**new_object_params)` 重新构造实例（[base.py:131](file:///workspace/sklearn/base.py#L131)）——**不调用 `fit`**，因此新对象不带任何拟合属性，是「未拟合」状态。
4. 健全性检查（[base.py:147-154](file:///workspace/sklearn/base.py#L147)）：构造后再次 `get_params(deep=False)`，逐个用 `is` 比对，若不一致说明 `__init__` 没有原样保存参数（比如做了变换），抛 `RuntimeError`。
5. 同步 `_metadata_request`、`_skl_callbacks`（按引用传递，因为回调设计为可被多克隆共享）、`_sklearn_output_config`。

「不复制数据」的含义是：clone 只克隆构造参数（超参数与子估计器），不克隆 `fit` 产生的拟合属性（如 `coef_`、`classes_`），因为新对象根本没拟合过。这正是交叉验证每折需要独立估计器实例的保证。

> 关于 `random_state`：若为整数，clone 后两实例结果完全一致（exact clone）；若为 `RandomState` 实例则会被深拷贝成独立状态（statistical clone）。

### 2.5 `__sklearn_tags__`：标签入口

位于 [base.py:537](file:///workspace/sklearn/base.py#L537)：

```python
def __sklearn_tags__(self):
    return Tags(
        estimator_type=None,
        target_tags=TargetTags(required=False),
        transformer_tags=None,
        regressor_tags=None,
        classifier_tags=None,
    )
```

`BaseEstimator` 提供的是「最朴素」的标签：无类型、目标可选、无转换/回归/分类能力。各 Mixin 通过 `super().__sklearn_tags__()` 在此基础上叠加能力标签。这是 scikit-learn 1.6 引入的 dataclass 化 Tags 系统，取代了旧的字典式 `_get_tags()`。

`__dir__`（[base.py:209](file:///workspace/sklearn/base.py#L209)）会过滤掉 `available_if` 装饰的条件方法，使 `dir(estimator)` 不暴露当前不可用的方法——这也是 `hasattr` 触发 `_check` 的副作用。

### 2.6 `_validate_params`：构造参数验证钩子

位于 [base.py:546](file:///workspace/sklearn/base.py#L546)：

```python
def _validate_params(self):
    validate_parameter_constraints(
        self._parameter_constraints,
        self.get_params(deep=False),
        caller_name=self.__class__.__name__,
    )
```

它读取类属性 `_parameter_constraints`（一个 `{参数名: [约束列表]}` 字典），用 `validate_parameter_constraints` 校验 `get_params(deep=False)` 取到的当前参数值。这个方法本身不主动调用，而是由 `_fit_context` 装饰器在 `fit` 前自动触发（见 §四）。例如 `Pipeline` 在 [pipeline.py:216](file:///workspace/sklearn/pipeline.py#L216) 声明了 `_parameter_constraints`，约束 `memory` 必须是 `None` / `str` / 实现 `cache` 方法的对象。

---

## 三、Mixin 体系逐一剖析（分）

scikit-learn 的 Mixin 全部定义在 [base.py](file:///workspace/sklearn/base.py) 中，每个 Mixin 职责单一：注入一个约定方法 + 设置对应 Tags。

### 3.1 MRO 顺序约束：为什么 Mixin 必须在 BaseEstimator 之前

这是自定义估计器最容易踩的坑。所有 Mixin 的 docstring 都醒目地写着：

```python
>>> # Mixin classes should always be on the left-hand side for a correct MRO
>>> class MyEstimator(ClassifierMixin, BaseEstimator):
```

原因在于 `__sklearn_tags__` 的 `super()` 链。以 `ClassifierMixin` 为例（[base.py:595](file:///workspace/sklearn/base.py#L595)）：

```python
def __sklearn_tags__(self):
    tags = super().__sklearn_tags__()
    tags.estimator_type = "classifier"
    tags.classifier_tags = ClassifierTags()
    tags.target_tags.required = True
    return tags
```

它调用 `super().__sklearn_tags__()` 拿到「上一层」的 Tags 再叠加。当继承顺序是 `class Foo(ClassifierMixin, BaseEstimator)` 时，MRO 为 `Foo → ClassifierMixin → BaseEstimator → ...`，`super()` 正确指向 `BaseEstimator`，链路通顺。

若反过来写 `class Foo(BaseEstimator, ClassifierMixin)`，MRO 变为 `Foo → BaseEstimator → ClassifierMixin`，`ClassifierMixin.__sklearn_tags__` 永远不会被调用（被 `BaseEstimator` 截断），`estimator_type` 仍为 `None`，`is_classifier(foo)` 返回 `False`——估计器「自称」不是分类器，行为静默错乱。

### 3.2 `ClassifierMixin` → `score` 委托 `accuracy_score`

位于 [base.py:561](file:///workspace/sklearn/base.py#L561)。它做三件事：

- `__sklearn_tags__` 设置 `estimator_type="classifier"`、`classifier_tags=ClassifierTags()`、`target_tags.required=True`（强制 `fit` 必须传 `y`）。
- 提供 `score` 方法，委托 `accuracy_score`（[base.py:602](file:///workspace/sklearn/base.py#L602)）。

```python
def score(self, X, y, sample_weight=None):
    from sklearn.metrics import accuracy_score
    return accuracy_score(y, self.predict(X), sample_weight=sample_weight)
```

注意**方法内延迟导入** `accuracy_score`：scikit-learn 严格规避循环依赖，`base.py` 是底层模块，不能在顶部 `import sklearn.metrics`（`metrics` 反过来依赖 `base`），因此把导入推迟到方法调用时。

### 3.3 `RegressorMixin` → `score` 委托 `r2_score`

位于 [base.py:631](file:///workspace/sklearn/base.py#L631)，结构与分类器对称：

```python
def __sklearn_tags__(self):
    tags = super().__sklearn_tags__()
    tags.estimator_type = "regressor"
    tags.regressor_tags = RegressorTags()
    tags.target_tags.required = True
    return tags

def score(self, X, y, sample_weight=None):
    from sklearn.metrics import r2_score
    y_pred = self.predict(X)
    return r2_score(y, y_pred, sample_weight=sample_weight)
```

同样使用方法内延迟导入 `r2_score`。`R²` 默认 `multioutput='uniform_average'`（自 0.23 起）。

### 3.4 `TransformerMixin` → `fit_transform` + 继承 `_SetOutputMixin`

位于 [base.py:875](file:///workspace/sklearn/base.py#L875)，声明为 `class TransformerMixin(_SetOutputMixin)`：

```python
class TransformerMixin(_SetOutputMixin):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags()
        return tags

    def fit_transform(self, X, y=None, **fit_params):
        if _routing_enabled():
            transform_params = self.get_metadata_routing().consumes(
                method="transform", params=fit_params.keys())
            if transform_params:
                warnings.warn(...)  # 提示用户自定义 fit_transform 以转发元数据到 transform
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        else:
            return self.fit(X, y, **fit_params).transform(X)
```

要点：

- **继承 `_SetOutputMixin`**：带来 `set_output(transform=...)` 能力，可让 `transform` 输出 pandas/polars DataFrame 而非 ndarray。这是 1.2 引入的 set_output API 的根基。
- **`fit_transform` 默认实现**：先 `fit` 再 `transform`，并按 `y` 是否为 `None` 选择一元/二元 `fit` 签名。
- **元数据路由告警**：若启用了 metadata routing 且 `transform` 会消费元数据，但默认 `fit_transform` 不会把元数据转发给 `transform`，则告警提示用户实现自定义 `fit_transform`。
- 若子类定义了 `get_feature_names_out`，`_SetOutputMixin` 会自动包装 `transform` / `fit_transform` 使其按 `set_output` 配置输出容器。

### 3.5 `ClusterMixin` → `fit_predict`

位于 [base.py:719](file:///workspace/sklearn/base.py#L719)：

```python
def __sklearn_tags__(self):
    tags = super().__sklearn_tags__()
    tags.estimator_type = "clusterer"
    if tags.transformer_tags is not None:
        tags.transformer_tags.preserves_dtype = []
    return tags

def fit_predict(self, X, y=None, **kwargs):
    self.fit(X, **kwargs)
    return self.labels_
```

`fit_predict` 默认实现是「先 `fit` 再返回 `self.labels_`」，注释明说「非优化实现，可覆盖」。注意若聚类器同时是转换器（`transformer_tags is not None`，如 `KMeans`），会把 `preserves_dtype` 置空——聚类变换通常不保证保留输入 dtype。

### 3.6 `OutlierMixin` / `DensityMixin` / `BiclusterMixin`

- **`OutlierMixin`**（[base.py:1112](file:///workspace/sklearn/base.py#L1112)）：设置 `estimator_type="outlier_detector"`，提供 `fit_predict` 返回 `-1`（异常）/ `1`（正常）。默认实现 `self.fit(X, **kwargs).predict(X)`，注释提到可被 `LocalOutlierFactor` 这类直推式检测器覆盖。
- **`DensityMixin`**（[base.py:1069](file:///workspace/sklearn/base.py#L1069)）：设置 `estimator_type="density_estimator"`，提供 `score` 但**空实现**（`pass`），由子类（如 `KernelDensity`、`GaussianMixture`）覆盖返回对数似然。
- **`BiclusterMixin`**（[base.py:773](file:///workspace/sklearn/base.py#L773)）：不设 `estimator_type`，提供 `biclusters_` 属性（返回 `rows_`、`columns_`）及 `get_indices` / `get_shape` / `get_submatrix` 三个辅助方法，服务于双聚类算法。

### 3.7 `MetaEstimatorMixin` / `MultiOutputMixin`

- **`MetaEstimatorMixin`**（[base.py:1194](file:///workspace/sklearn/base.py#L1194)）：**空类**，仅作标记。docstring 说明 1.6 起移除了 `_required_parameters`（测试已重构不再需要）。它的存在让 `Pipeline`、`GridSearchCV` 等元估计器可被识别。
- **`MultiOutputMixin`**（[base.py:1225](file:///workspace/sklearn/base.py#L1225)）：设置 `target_tags.multi_output=True`，标记支持多输出目标（如 `MultiOutputRegressor`）。

### 3.8 `OneToOneFeatureMixin` / `ClassNamePrefixFeaturesOutMixin`

这两个 Mixin 专门为转换器提供 `get_feature_names_out` 的默认实现：

- **`OneToOneFeatureMixin`**（[base.py:975](file:///workspace/sklearn/base.py#L975)）：假设输入输出特征一一对应（如 `StandardScaler`）。`get_feature_names_out` 直接返回输入特征名，若无 `feature_names_in_` 则生成 `["x0", "x1", ...]`。调用 `check_is_fitted(self, attributes="n_features_in_")` 强制已拟合。
- **`ClassNamePrefixFeaturesOutMixin`**（[base.py:1021](file:///workspace/sklearn/base.py#L1021)）：用于生成新特征的转换器（如 `PCA` 输出 `["pca0", "pca1", ...]`）。要求子类在 `fit` 中设置 `self._n_features_out`，特征名由「小写类名 + 索引」拼接。

### 3.9 Mixin 继承关系总览

```mermaid
classDiagram
    class BaseEstimator {
        +get_params(deep)
        +set_params(**params)
        +__sklearn_clone__()
        +__sklearn_tags__()
        +_validate_params()
    }
    class ClassifierMixin {
        +score(X, y)
        +__sklearn_tags__()
    }
    class RegressorMixin {
        +score(X, y)
        +__sklearn_tags__()
    }
    class TransformerMixin {
        +fit_transform(X, y)
        +set_output(transform)
    }
    class ClusterMixin {
        +fit_predict(X, y)
    }
    class OutlierMixin {
        +fit_predict(X, y)
    }
    class DensityMixin {
        +score(X)
    }
    class BiclusterMixin {
        +biclusters_
        +get_indices(i)
        +get_shape(i)
    }
    class OneToOneFeatureMixin {
        +get_feature_names_out()
    }
    class ClassNamePrefixFeaturesOutMixin {
        +get_feature_names_out()
    }
    class MetaEstimatorMixin
    class MultiOutputMixin

    ClassifierMixin ..> BaseEstimator : super
    RegressorMixin ..> BaseEstimator : super
    ClusterMixin ..> BaseEstimator : super
    OutlierMixin ..> BaseEstimator : super
    DensityMixin ..> BaseEstimator : super
    TransformerMixin --|> _SetOutputMixin
    OneToOneFeatureMixin ..> BaseEstimator : super
    ClassNamePrefixFeaturesOutMixin ..> BaseEstimator : super
```

*图 3-2：BaseEstimator 与各 Mixin 的继承/委托关系。实线箭头表示继承，虚线箭头表示 `super().__sklearn_tags__()` 调用链方向*

### 3.10 MRO 顺序约束示意

```mermaid
flowchart TD
    Start([定义估计器]) --> Q1{Mixin 在左?}
    Q1 -->|是 正确| Correct["class Foo(ClassifierMixin, BaseEstimator)"]
    Q1 -->|否 错误| Wrong["class Foo(BaseEstimator, ClassifierMixin)"]

    Correct --> MRO1["MRO: Foo - ClassifierMixin - BaseEstimator"]
    MRO1 --> Chain1["super 链: ClassifierMixin 调 BaseEstimator"]
    Chain1 --> Result1["estimator_type = classifier"]
    Result1 --> OK([is_classifier 返回 True])

    Wrong --> MRO2["MRO: Foo - BaseEstimator - ClassifierMixin"]
    MRO2 --> Chain2["BaseEstimator 截断 super 链"]
    Chain2 --> Result2["estimator_type 仍为 None"]
    Result2 --> Fail([is_classifier 返回 False 静默错乱])
```

*图 3-3：Mixin 必须写在 BaseEstimator 左侧，否则 `__sklearn_tags__` 的 super 链被截断，Tags 静默失效*

---

## 四、`_fit_context` 装饰器工作原理（分）

定义于 [base.py:1356](file:///workspace/sklearn/base.py#L1356)，是 scikit-learn 1.3 引入的 `fit` 方法统一包装器。所有官方估计器的 `fit` 都用 `@_fit_context(prefer_skip_nested_validation=...)` 装饰。

```python
def _fit_context(*, prefer_skip_nested_validation):
    def decorator(fit_method):
        @functools.wraps(fit_method)
        def wrapper(estimator, *args, **kwargs):
            from sklearn.callback._callback_support import callback_management_context
            global_skip_validation = get_config()["skip_parameter_validation"]
            partial_fit_and_fitted = (
                fit_method.__name__ == "partial_fit" and _is_fitted(estimator)
            )
            if not global_skip_validation and not partial_fit_and_fitted:
                estimator._validate_params()
            with (
                config_context(
                    skip_parameter_validation=(
                        prefer_skip_nested_validation or global_skip_validation
                    )
                ),
                callback_management_context(estimator),
            ):
                return fit_method(estimator, *args, **kwargs)
        return wrapper
    return decorator
```

核心逻辑分三步：

1. **参数验证（一次）**：读取全局配置 `skip_parameter_validation`，若未跳过且不是「已拟合的 `partial_fit`」，则调用 `estimator._validate_params()` 校验构造参数。对 `partial_fit` 已拟合的情况跳过，避免重复验证。
2. **嵌套验证控制**：进入 `config_context(skip_parameter_validation=prefer_skip_nested_validation or global_skip_validation)` 上下文。`prefer_skip_nested_validation=True` 表示「我的参数已经在外层验证过了，内部调用其他估计器时跳过验证」，避免 `GridSearchCV` 这种元估计器反复验证同一参数。
3. **回调上下文**：进入 `callback_management_context(estimator)`，为回调系统（1.7+ 引入的训练回调）提供上下文支持。

`prefer_skip_nested_validation` 的取值约定：

- **大多数估计器设 `True`**：因为它们的参数在 `fit` 入口已被 `_validate_params` 验证，内部传给底层函数的参数是可信的。
- **元估计器设 `False`**：如 `Pipeline`（[pipeline.py:587](file:///workspace/sklearn/pipeline.py#L587)），因为它的 `steps` 参数是用户传入的估计器对象，尚未验证，需要让内部估计器各自验证。

这种「外层验证一次 + 上下文控制内层是否再验证」的设计，在保证安全性的同时避免了验证开销叠加。

---

## 五、Pipeline 深度剖析（分）

`Pipeline` 定义于 [pipeline.py:93](file:///workspace/sklearn/pipeline.py#L93)，继承自 `CallbackSupportMixin, _BaseComposition`。注意它**不直接继承 `BaseEstimator`**，而是通过 `_BaseComposition`（[metaestimators.py:19](file:///workspace/sklearn/utils/metaestimators.py#L19)）间接继承——`_BaseComposition(BaseEstimator, metaclass=ABCMeta)`。

### 5.1 顺序执行模型与 `available_if` 条件方法

Pipeline 的核心契约：中间步骤必须是转换器（`fit` + `transform`），最终步骤只需 `fit`。`predict` / `predict_proba` / `transform` / `decision_function` / `score_samples` / `predict_log_proba` / `score` / `inverse_transform` 等方法**只有当最终估计器实现对应方法时才「存在」于 Pipeline 上**——这通过 `available_if` 装饰器实现。

`available_if` 定义于 [_available_if.py:57](file:///workspace/sklearn/utils/_available_if.py#L57)，本质是一个描述符 `_AvailableIfDescriptor`：

```python
def available_if(check):
    return lambda fn: _AvailableIfDescriptor(fn, check, attribute_name=fn.__name__)
```

`_AvailableIfDescriptor.__get__`（[_available_if.py:39](file:///workspace/sklearn/utils/_available_if.py#L39)）在访问属性时调用 `check(self)`，返回假值或抛异常则抛 `AttributeError`，使 `hasattr(pipe, 'predict')` 返回 `False`。这就是「条件方法」的底层机制。

Pipeline 用两个检查函数：

- **`_final_estimator_has(attr)`**（[pipeline.py:40](file:///workspace/sklearn/pipeline.py#L40)）：检查最终估计器是否有 `attr`，用于 `predict` / `predict_proba` / `decision_function` / `score_samples` / `predict_log_proba` / `score` / `fit_predict`。
- **`_can_transform`** / **`_can_fit_transform`** / **`_can_inverse_transform`**：检查最终估计器是否能转换/逆转换。

例如 `predict` 的声明（[pipeline.py:757](file:///workspace/sklearn/pipeline.py#L757)）：

```python
@available_if(_final_estimator_has("predict"))
def predict(self, X, **params):
    check_is_fitted(self)
    Xt = X
    if not _routing_enabled():
        for _, name, transform in self._iter(with_final=False):
            Xt = transform.transform(Xt)
        return self.steps[-1][1].predict(Xt, **params)
    ...
```

执行模式清晰：先把 `X` 依次过每个中间 transformer 的 `transform`，再把变换后的 `Xt` 喂给最终估计器的 `predict`。`fit` / `fit_transform` / `fit_predict` 还额外叠加 `@_fit_context(prefer_skip_nested_validation=False)`，因为这些方法会触发拟合，需要参数验证。

### 5.2 `passthrough` / `None` / `drop` 占位符

Pipeline 在 [pipeline.py:299](file:///workspace/sklearn/pipeline.py#L299) 的 `_validate_steps` 中处理占位符：

- **中间步骤**：`None` 或 `"passthrough"` 被允许，表示该步骤不做任何变换（直接透传）。其他对象必须实现 `fit`（或 `fit_transform`）+ `transform`。
- **最终步骤**：允许 `None` 或 `"passthrough"`（视为恒等变换），其他必须实现 `fit`。

`_iter`（[pipeline.py:337](file:///workspace/sklearn/pipeline.py#L337)）的 `filter_passthrough=True`（默认）会跳过 `None` 和 `"passthrough"` 步骤。`_fit`（[pipeline.py:544](file:///workspace/sklearn/pipeline.py#L544)）中遇到占位符直接 `continue`，只记录耗时与回调。

`"drop"` 在 `Pipeline` 中**不直接支持**（`_validate_steps` 不识别），它是 `FeatureUnion` 与 `ColumnTransformer` 的占位符。`FeatureUnion._iter`（[pipeline.py:1848](file:///workspace/sklearn/pipeline.py#L1848)）中 `"drop"` 被跳过、`"passthrough"` 被替换为 `FunctionTransformer(feature_names_out="one-to-one")`。

### 5.3 `memory` 缓存机制

`Pipeline.__init__` 接收 `memory` 参数（[pipeline.py:224](file:///workspace/sklearn/pipeline.py#L224)），在 `_fit` 中（[pipeline.py:534](file:///workspace/sklearn/pipeline.py#L534)）经 `check_memory` 转为 `joblib.Memory` 实例：

```python
memory = check_memory(self.memory)
fit_transform_one_cached = memory.cache(
    _fit_transform_one_with_callbacks,
    ignore=["caller", "callback_ctx"],
)
```

关键点：

- 用 `memory.cache` 包装 `_fit_transform_one_with_callbacks`，使每个 transformer 的 `fit_transform` 结果按参数哈希缓存。
- `ignore=["caller", "callback_ctx"]`：调用者与回调上下文不参与哈希，否则 Pipeline 状态/上下文变化会导致缓存失效。
- **缓存触发克隆**：[pipeline.py:555-560](file:///workspace/sklearn/pipeline.py#L555) 中，若 `memory.location is not None`（即启用了缓存），则 `clone(transformer)` 后再拟合；若 `location is None`（缓存禁用），保留原对象以兼容旧行为。
- **最终步骤永不缓存**：`_fit` 只迭代 `with_final=False` 的步骤，最终估计器在 `fit` 方法中直接调用。
- 缓存命中时，`steps` 中对应位置被替换为从缓存加载的已拟合 transformer（[pipeline.py:582](file:///workspace/sklearn/pipeline.py#L582)）。

缓存的价值在于 `GridSearchCV` 场景：同一 transformer 在不同超参数组合下被反复拟合，若其参数未变则可直接复用缓存，大幅加速搜索。

### 5.4 `__sklearn_tags__` 委托策略

位于 [pipeline.py:1235](file:///workspace/sklearn/pipeline.py#L1235)，是 Pipeline 最精巧的设计之一——它从不同步骤聚合不同标签：

```python
def __sklearn_tags__(self):
    tags = super().__sklearn_tags__()
    if not self.steps:
        return tags
    try:
        if self.steps[0][1] is not None and self.steps[0][1] != "passthrough":
            tags.input_tags.pairwise = get_tags(self.steps[0][1]).input_tags.pairwise
        tags.input_tags.sparse = all(
            get_tags(step).input_tags.sparse
            for name, step in self.steps
            if step is not None and step != "passthrough"
        )
    except (ValueError, AttributeError, TypeError):
        pass
    try:
        if self.steps[-1][1] is not None and self.steps[-1][1] != "passthrough":
            last_step_tags = get_tags(self.steps[-1][1])
            tags.estimator_type = last_step_tags.estimator_type
            tags.target_tags.multi_output = last_step_tags.target_tags.multi_output
            tags.classifier_tags = deepcopy(last_step_tags.classifier_tags)
            tags.regressor_tags = deepcopy(last_step_tags.regressor_tags)
            tags.transformer_tags = deepcopy(last_step_tags.transformer_tags)
    except (ValueError, AttributeError, TypeError):
        pass
    return tags
```

聚合规则：

| 标签 | 取值来源 | 逻辑 |
|------|----------|------|
| `estimator_type` | 最后一步 | Pipeline 的「身份」由最终估计器决定（最终是分类器则 Pipeline 是分类器） |
| `classifier_tags` / `regressor_tags` / `transformer_tags` | 最后一步 | `deepcopy` 防止污染原估计器标签 |
| `target_tags.multi_output` | 最后一步 | 是否支持多输出由最终估计器决定 |
| `input_tags.pairwise` | 第一步 | 输入是否为预计算核矩阵，只与第一步相关（核矩阵在第一步就被消费） |
| `input_tags.sparse` | 所有步骤的交集 | `all(...)`，只有每一步都接受稀疏，Pipeline 才接受稀疏 |

注释特别提醒 `sparse` 标签**可能不准**：例如 `Pipeline([PCA(), estimator])`，PCA 会把稀疏输入转为稠密输出，即使最终 estimator 不接受稀疏，Pipeline 整体仍能处理稀疏输入——但标签会标记为 `sparse=False`。这是已知的设计折衷。

`try/except` 包裹是为了在 `steps` 尚未验证（`fit` 未调用）时容错，避免 `__sklearn_tags__` 抛错阻断 `hasattr` 检查。

### 5.5 `__sklearn_is_fitted__` 检查最后一个非 passthrough 步骤

位于 [pipeline.py:1323](file:///workspace/sklearn/pipeline.py#L1323)：

```python
def __sklearn_is_fitted__(self):
    last_step = None
    for _, estimator in reversed(self.steps):
        if estimator != "passthrough":
            last_step = estimator
            break
    if last_step is None:
        return True
    try:
        check_is_fitted(last_step)
        return True
    except NotFittedError:
        return False
```

逻辑：从后往前找第一个非 `passthrough` 步骤，检查它是否已拟合。注释说明只检查最后一步的理由——若最后一步已拟合，则前面的步骤必然也已拟合（`fit` 是顺序执行的）。全 `passthrough` 的 Pipeline 视为已拟合。

### 5.6 Pipeline 数据流

```mermaid
flowchart LR
    X([输入 X]) --> S1[步骤1 transformer]
    S1 -->|fit_transform| X1[变换后 X1]
    X1 --> S2[步骤2 transformer]
    S2 -->|fit_transform| X2[变换后 X2]
    X2 --> S3[步骤3 最终估计器]
    S3 -->|fit| Fit([拟合完成])
    S3 -->|predict| Y([输出 y_pred])

    subgraph Fit阶段
        S1
        S2
        S3
    end
```

*图 3-4：Pipeline 顺序数据流。fit 阶段每个 transformer 调 fit_transform 把 X 逐步变换，最终估计器调 fit；predict 阶段每个 transformer 调 transform，最终估计器调 predict*

### 5.7 clone 流程

```mermaid
sequenceDiagram
    participant Caller as 调用者
    participant Clone as clone
    participant Est as 原估计器
    participant New as 新估计器

    Caller->>Clone: clone(estimator)
    Clone->>Est: hasattr __sklearn_clone__?
    alt 有 __sklearn_clone__
        Clone->>Est: estimator.__sklearn_clone__()
        Est->>Est: _clone_parametrized(self)
    else 无
        Clone->>Est: _clone_parametrized(estimator)
    end
    Clone->>Est: get_params(deep=False)
    Est-->>Clone: 顶层参数字典
    loop 每个参数
        Clone->>Clone: clone(param, safe=False) 递归克隆子估计器
    end
    Clone->>New: klass(**new_params) 不调 fit
    Clone->>New: get_params(deep=False) 健全性检查
    New-->>Clone: 实际参数
    Clone->>Clone: is 比对两份参数
    alt 不一致
        Clone-->>Caller: RuntimeError __init__ 修改了参数
    else 一致
        Clone->>New: 同步 _metadata_request / _skl_callbacks / _sklearn_output_config
        New-->>Caller: 未拟合的新估计器
    end
```

*图 3-5：clone 流程时序图。核心是「取参数 → 递归克隆参数 → 重新构造 → 健全性检查」，全程不调用 fit，因此新对象不带任何拟合属性*

---

## 六、FeatureUnion 并行拼接（分）

`FeatureUnion` 定义于 [pipeline.py:1626](file:///workspace/sklearn/pipeline.py#L1626)，声明为 `class FeatureUnion(TransformerMixin, _BaseComposition)`。与 `Pipeline` 的「串联」不同，它把多个 transformer **并联**应用，再横向拼接（hstack）结果。

### 6.1 并行执行

核心是 `_parallel_func`（[pipeline.py:2050](file:///workspace/sklearn/pipeline.py#L2050)）：

```python
def _parallel_func(self, X, y, func, routed_params):
    self.transformer_list = list(self.transformer_list)
    self._validate_transformers()
    self._validate_transformer_weights()
    transformers = list(self._iter())
    return Parallel(n_jobs=self.n_jobs)(
        delayed(func)(transformer, X, y, weight,
            message_clsname="FeatureUnion",
            message=self._log_message(name, idx, len(transformers)),
            params=routed_params[name])
        for idx, (name, transformer, weight) in enumerate(transformers, 1)
    )
```

使用 `joblib.Parallel` + `delayed` 并行调度，每个 transformer 独立处理同一份 `X`，结果收集后拼接。`fit` 调 `_fit_one`（只拟合不转换），`fit_transform` 调 `_fit_transform_one`（拟合并转换）。

### 6.2 `_hstack` 多后端拼接

位于 [pipeline.py:2113](file:///workspace/sklearn/pipeline.py#L2113)，支持三种数据形态：

```python
def _hstack(self, Xs):
    xp, _ = get_namespace(*Xs)
    for X, (name, _) in zip(Xs, self.transformer_list):
        if hasattr(X, "shape") and len(X.shape) != 2:
            raise ValueError(...)
    adapter = _get_container_adapter("transform", self)
    if adapter and all(adapter.is_supported_container(X) for X in Xs):
        self._transformers_feature_names_out = [X.columns for X in Xs]
        Xs = [adapter.rename_columns(copy(X), [...]) for i, X in enumerate(Xs)]
        return adapter.hstack(Xs)
    if any(sparse.issparse(f) for f in Xs):
        return sparse.hstack(Xs).tocsr()
    return xp.concat(Xs, axis=1)
```

三档策略：

1. **DataFrame 容器（pandas/polars）**：若所有结果都是支持的容器，用 `adapter.hstack` 拼接。先重命名列避免冲突（最终列名由 `set_output` 包装器通过 `get_feature_names_out` 重新生成），并缓存 `columns` 供未实现 `get_feature_names_out` 的 transformer 兜底。用 `copy(X)` 浅拷贝避免改原 DataFrame。
2. **稀疏矩阵**：若任一结果是稀疏矩阵，用 `scipy.sparse.hstack` 拼接并转 `csr` 格式。
3. **Array API（NumPy 及兼容数组库）**：用 `xp.concat(Xs, axis=1)` 拼接，`xp` 由 `get_namespace(*Xs)` 推断，支持 Array API 标准。

这种「容器优先、稀疏次之、兜底 Array API」的分层设计，使 FeatureUnion 能无缝处理混合输出类型。

### 6.3 特征名生成

`get_feature_names_out`（[pipeline.py:1863](file:///workspace/sklearn/pipeline.py#L1863)）调用各 transformer 的 `get_feature_names_out`，再由 `_add_prefix_for_feature_names_out`（[pipeline.py:1896](file:///workspace/sklearn/pipeline.py#L1896)）处理前缀：

- `verbose_feature_names_out=True`（默认）：每列加 `{transformer_name}__{i}` 前缀，保证唯一。
- `verbose_feature_names_out=False`：不加前缀，但检查唯一性，冲突则抛 `ValueError` 并提示开启前缀。

---

## 七、`make_pipeline` / `make_union` 自动命名（分）

`make_pipeline` 位于 [pipeline.py:1471](file:///workspace/sklearn/pipeline.py#L1471)，`make_union` 位于 [pipeline.py:2234](file:///workspace/sklearn/pipeline.py#L2234)。两者都是构造便捷函数，核心是 `_name_estimators`（[pipeline.py:1447](file:///workspace/sklearn/pipeline.py#L1447)）：

```python
def _name_estimators(estimators):
    names = [
        estimator if isinstance(estimator, str) else type(estimator).__name__.lower()
        for estimator in estimators
    ]
    namecount = defaultdict(int)
    for est, name in zip(estimators, names):
        namecount[name] += 1
    for k, v in list(namecount.items()):
        if v == 1:
            del namecount[k]
    for i in reversed(range(len(estimators))):
        name = names[i]
        if name in namecount:
            names[i] += "-%d" % namecount[name]
            namecount[name] -= 1
    return list(zip(names, estimators))
```

命名规则：

1. 取类名小写作为基础名（如 `StandardScaler` → `standardscaler`）。
2. 统计同名次数，只保留出现 ≥2 次的名字。
3. **倒序**加序号后缀 `-N`：例如两个 `PCA` 实例会被命名为 `pca-1`、`pca-2`（倒序是为了让第一个实例拿到最大序号，保持与历史行为兼容）。

因此 `make_pipeline(StandardScaler(), SVC())` 等价于 `Pipeline([('standardscaler', StandardScaler()), ('svc', SVC())])`。这种自动命名让用户无需手写步骤名，又能保证 `set_params(svc__C=10)` 这种调参语法可用。

`make_union` 同理，只是构造的是 `FeatureUnion`。

---

## 八、本篇小结（总）

### 要点回顾

本篇从「协议优先」的视角剖析了 scikit-learn 的核心 API 基础设施：

1. **`BaseEstimator` 是地基**：通过 `_get_param_names` 反射 `__init__` 签名，`get_params` / `set_params` 实现 `<component>__<param>` 嵌套参数语法，`__getstate__` / `__setstate__` 处理 pickle 版本兼容，`clone` 通过「取参数-重构-健全性检查」实现深拷贝参数但不复制数据，`_validate_params` 配合 `_fit_context` 装饰器在 `fit` 前自动验证构造参数。

2. **Mixin 是功能积木**：每个 Mixin 职责单一，注入一个约定方法（`score` / `fit_transform` / `fit_predict`）并设置对应 Tags。MRO 顺序硬约束「Mixin 在左、BaseEstimator 在右」保证 `super().__sklearn_tags__()` 链不断裂。方法内延迟导入（如 `accuracy_score`）规避循环依赖。

3. **`Pipeline` 是串联流水线**：中间步骤必须是转换器，最终步骤决定 Pipeline 身份。`available_if` 描述符让 `predict` / `transform` 等方法按需暴露。`memory` 缓存中间 transformer 加速网格搜索。`__sklearn_tags__` 从不同步骤聚合不同标签（类型取最后一步、pairwise 取第一步、sparse 取交集）。

4. **`FeatureUnion` 是并联拼接器**：`joblib.Parallel` 并行执行各 transformer，`_hstack` 分层处理 DataFrame / 稀疏 / Array API 三种输出形态。

5. **`make_pipeline` / `make_union` 自动命名**：小写类名 + 重名倒序加序号，免去手写步骤名。

### 关联阅读

- **[04_工具系统与验证机制.md](04_工具系统与验证机制.md)**：深入 `_parameter_constraints` 约束体系、`_SetOutputMixin` 的 set_output 实现、Tags dataclass 全貌。
- **[05_估计器验证与测试体系.md](05_估计器验证与测试体系.md)**：`check_estimator` 如何基于本篇协议与 Tags 自动验证自定义估计器。
- **[13_设计模式总结与最佳实践.md](13_设计模式总结与最佳实践.md)**：从设计模式视角归纳协议/Mixin/Tags/路由等模式，含自定义估计器完整指南。
- **[10_预处理与特征工程.md](10_预处理与特征工程.md)**：`ColumnTransformer` 如何复用 `_BaseComposition` 与 `available_if` 机制组合列级变换。

> **AI 协作披露**：本文档由 AI 协助生成，基于对 scikit-learn 源码的实际阅读与分析。源码引用均指向真实文件路径，但部分描述可能需要人工复核。
