# 08 · 线性模型与支持向量机

> 基于 scikit-learn `main` 分支（commit `6b9e392`，版本 `1.10.dev0`）源码分析。

## 一、本篇导读（总）

线性模型与支持向量机（SVM）是 scikit-learn 中体量最大、算法谱系最完整的模块之一。公共 API 清单 [_linear_model/__init__.py:63](file:///workspace/sklearn/linear_model/__init__.py#L63) 导出了 44 个符号，覆盖从最小二乘、岭回归、Lasso、逻辑回归、SGD、贝叶斯回归、鲁棒回归、广义线性模型到 LARS 的全部经典线性算法；而 [svm/__init__.py](file:///workspace/sklearn/svm/__init__.py) 则通过 Cython 包装 libsvm/liblinear 两个 C++ 库，提供 SVC/SVR/LinearSVC/OneClassSVM 等 8 个核心符号。

![超平面隐喻](images/08_hyperplane.png)

*图 8-1：超平面隐喻——线性模型与 SVM 的共同几何直觉是在样本空间中寻找一个"分离超平面" wᵀx+b=0；正则化决定超平面的"姿态"，核函数决定它"所在的空间"，求解器决定"如何抵达"它。*

### 核心结论速览

1. **统一的抽象骨架**：所有线性模型共享 [_base.py:284](file:///workspace/sklearn/linear_model/_base.py#L284) 的 `LinearModel` 基类与 `LinearClassifierMixin`、`SparseCoefMixin` 等混入，决策函数恒为 `X @ coef_.T + intercept_`。
2. **求解器是第一公民**：同一目标函数（如 L2 损失 + L2 正则）在不同规模/稀疏度下有 `svd / cholesky / sparse_cg / lsqr / sag / saga / lbfgs` 七种求解器，由 `resolve_solver` 自动路由。
3. **Cython 是性能底座**：坐标下降（[_cd_fast.pyx](file:///workspace/sklearn/linear_model/_cd_fast.pyx)）、SGD（[_sgd_fast.pyx.tp](file:///workspace/sklearn/linear_model/_sgd_fast.pyx.tp)）、SAG/SAGA（[_sag_fast.pyx.tp](file:///workspace/sklearn/linear_model/_sag_fast.pyx.tp)）以及 SVM 底层（[_libsvm.pyx](file:///workspace/sklearn/svm/_libsvm.pyx) / [_liblinear.pyx](file:///workspace/sklearn/svm/_liblinear.pyx)）均下沉到编译层；其中 `.pyx.tp` 模板用 Tempita 生成单/双精度双版本。
4. **正则化三态**：L2（Ridge）、L1（Lasso，产生稀疏）、L1+L2（ElasticNet）。L1 类模型普遍提供 `*_path` 路径函数，可一次扫描整条正则化路径。
5. **SVM 的两套实现**：核 SVM（SVC/SVR/NuSVC/NuSVR/OneClassSVM）走 libsvm，时间复杂度 ≥ O(n²)；线性 SVM（LinearSVC/LinearSVR）走 liblinear，可扩展到百万级样本。

---

## 二、linear_model/_base.py 基础

[_base.py](file:///workspace/sklearn/linear_model/_base.py) 是整个 linear_model 包的地基，定义了抽象基类、分类/稀疏混入、数据预处理工具，以及最朴素的 `LinearRegression`。

### 2.1 LinearRegression（OLS / SVD / lstsq）

`LinearRegression` 继承自 [`RegressorMixin, MultiOutputLinearModel`](file:///workspace/sklearn/linear_model/_base.py#L519)，目标函数是最小化残差平方和 `||y - Xw||²`。其 [`fit`](file:///workspace/sklearn/linear_model/_base.py#L654) 按数据形态分三条求解路径：

- **稠密数据**：调用 `scipy.linalg.lstsq`（基于 SVD），同时返回 `rank_` 与 `singular_`（[L752](file:///workspace/sklearn/linear_model/_base.py#L752)）。SVD 路径数值最稳，能正确处理秩亏矩阵。
- **稀疏数据**：构造一个 `LinearOperator` 隐式实现 `(X - X_offset)` 的矩阵乘，再交给 `scipy.sparse.linalg.lsqr` 迭代求解（[L736-L741](file:///workspace/sklearn/linear_model/_base.py#L736)），`tol` 同时作为 `atol/btol`。
- **正约束**：当 `positive=True` 时调用 `scipy.optimize.nnls`（非负最小二乘），多目标时按列并行。

`tol` 自 1.7 起在稀疏场景生效，1.9 起扩展到稠密场景（作为 `lstsq` 的 `cond`）。

### 2.2 _base.py 辅助函数

| 函数 | 行号 | 作用 |
|------|------|------|
| [`make_dataset`](file:///workspace/sklearn/linear_model/_base.py#L60) | L60 | 为 SGD 系封装 `ArrayDataset32/64`、`CSRDataset32/64`（来自 `_seq_dataset`），按 dtype 选择单/双精度；稀疏输入下 `intercept_decay=0.01` 抑制截距震荡 |
| [`_preprocess_data`](file:///workspace/sklearn/linear_model/_base.py#L113) | L113 | 线性模型通用预处理：中心化 X、y（稀疏 X 仅记录 `X_offset` 不就地中心化）、按 `sample_weight` 重缩放 |
| [`_rescale_data`](file:///workspace/sklearn/linear_model/_base.py#L223) | L223 | 将 `‖y-Xw‖²_S`（S=diag(sw)）化为 `‖√S·y - √S·Xw‖²`，使加权最小二乘归约为普通最小二乘 |
| [`_pre_fit`](file:///workspace/sklearn/linear_model/_base.py#L832) | L832 | L1/L0 模型 `fit` 入口的统一前处理：调用 `_preprocess_data` + 按需预计算 Gram 矩阵 `XᵀX` 与 `Xy=Xᵀy` |
| [`_check_precomputed_gram_matrix`](file:///workspace/sklearn/linear_model/_base.py#L768) | L768 | 抽检用户传入的 Gram 矩阵单元素是否与 X 一致 |

### 2.3 关键 Mixin

- [`LinearModel`](file:///workspace/sklearn/linear_model/_base.py#L284)（抽象基类）：定义 `_decision_function` / `predict` / `_set_intercept`，是绝大多数线性估计器的父类。
- [`LinearClassifierMixin`](file:///workspace/sklearn/linear_model/_base.py#L360)：提供 `decision_function`（`X @ coefᵀ + intercept`）、`predict`（argmax）、`_predict_proba_lr`（OvR 概率归一化）。
- [`SparseCoefMixin`](file:///workspace/sklearn/linear_model/_base.py#L454)：`densify()` / `sparsify()` 在 ndarray 与 CSR 间转换 `coef_`，L1 模型可用其压缩存储。

---

## 三、linear_model/_ridge.py · Ridge 系列

### 3.1 ridge_regression 与七种求解器

核心函数 [`ridge_regression`](file:///workspace/sklearn/linear_model/_ridge.py#L415) 求解 `min ‖y - Xw‖² + α‖w‖²`，按 `solver` 分派到七个底层例程：

| 求解器 | 实现函数 | 行号 | 特点 |
|--------|----------|------|------|
| `svd` | [`_solve_svd`](file:///workspace/sklearn/linear_model/_ridge.py#L299) | L299 | SVD 求伪逆，最稳但最慢；不支持稀疏 |
| `cholesky` | [`_solve_cholesky`](file:///workspace/sklearn/linear_model/_ridge.py#L215) | L215 | Cholesky 分解 `(XᵀX + αI)w = Xᵀy`，闭式解 |
| `cholesky_kernel` | [`_solve_cholesky_kernel`](file:///workspace/sklearn/linear_model/_ridge.py#L237) | L237 | 核岭回归：对核矩阵 K 做 Cholesky |
| `sparse_cg` | [`_solve_sparse_cg`](file:///workspace/sklearn/linear_model/_ridge.py#L86) | L86 | 共轭梯度，适合大规模稀疏 |
| `lsqr` | [`_solve_lsqr`](file:///workspace/sklearn/linear_model/_ridge.py#L159) | L159 | `scipy.sparse.linalg.lsqr`，迭代最快 |
| `sag/saga` | `sag_solver`（见第八节） | — | 随机平均梯度，n 与 p 都大时优 |
| `lbfgs` | [`_solve_lbfgs`](file:///workspace/sklearn/linear_model/_ridge.py#L311) | L311 | 仅 `positive=True` 时使用 |

[`resolve_solver`](file:///workspace/sklearn/linear_model/_ridge.py#L835) 负责 `solver='auto'` 的自动选择逻辑（按稀疏性、是否正约束、是否拟合截距等）。

### 3.2 Ridge / RidgeClassifier

- [`Ridge`](file:///workspace/sklearn/linear_model/_ridge.py#L1022)：标准岭回归，支持多目标（`y` 2D）、`alpha` 可按目标差异化。
- [`_RidgeClassifierMixin`](file:///workspace/sklearn/linear_model/_ridge.py#L1290)：把回归输出经符号函数转分类；[`RidgeClassifier`](file:///workspace/sklearn/linear_model/_ridge.py#L1389) 内部对 `LabelBinarizer` 后的 `-1/+1` y 做岭回归。

### 3.3 RidgeCV / RidgeClassifierCV

[`_RidgeGCV`](file:///workspace/sklearn/linear_model/_ridge.py#L1755) 实现"广义交叉验证"（GCV）：利用 SVD 一次性算出"留一"近似误差，无需真正切分。`RidgeCV`（[L2658](file:///workspace/sklearn/linear_model/_ridge.py#L2658)）与 `RidgeClassifierCV`（[L2869](file:///workspace/sklearn/linear_model/_ridge.py#L2869)）在其上做 α 网格搜索。`gcv_mode` 由 [`_check_gcv_mode`](file:///workspace/sklearn/linear_model/_ridge.py#L1624) 按 `n_samples` 与 `n_features` 关系自动选定 `svd` 或 `eigen`。

---

## 四、linear_model/_coordinate_descent.py · Lasso / ElasticNet

### 4.1 目标函数与坐标下降

`ElasticNet`（[L891](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L891)）最小化：

```
(1/(2n)) ‖y - Xw‖² + α·l1_ratio·‖w‖₁ + 0.5·α·(1-l1_ratio)·‖w‖²
```

`l1_ratio=1` 即 [`Lasso`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L1336)（纯 L1）；`l1_ratio=0` 退化为岭。求解采用坐标下降（Coordinate Descent, CD）：每次只优化一个 `w_j`，固定其余坐标，得到闭式软阈值更新。[`ElasticNet.fit`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L1196) 通过 `_pre_fit` 预处理 + 调用 `self.path`（即 `enet_path`）完成单 α 拟合，多目标按列循环。

### 4.2 _cd_fast.pyx 加速

实际坐标下降在 [_cd_fast.pyx](file:///workspace/sklearn/linear_model/_cd_fast.pyx) 中实现，`enet_path`（[L479](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L479)）按数据形态选择三个入口之一：

- **稀疏**：`cd_fast.sparse_enet_coordinate_descent`（[L789](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L789)），传入 CSR 的 `data/indices/indptr` 与 `X_mean` 实现隐式中心化。
- **Gram 预计算**：`cd_fast.enet_coordinate_descent_gram`（[L832](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L832)），当 `n_samples > n_features` 时预存 `XᵀX` 加速。
- **多任务**：`cd_fast.enet_coordinate_descent_multi_task`（[L808](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L808)），联合优化多个目标共享的 L1/L2 惩罚。

`selection` 参数（`cyclic`/`random`）控制坐标遍历顺序；`random` 在高 tol 下显著加速。正则化强度由 `l1_reg = α·l1_ratio·n_samples`、`l2_reg = α·(1-l1_ratio)·n_samples` 缩放（[L786-L787](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L786)）。

### 4.3 多任务与 CV 变体

| 类 | 行号 | 说明 |
|----|------|------|
| [`MultiTaskElasticNet`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L2573) | L2573 | y 为 2D，L1/L2 惩罚作用于 `‖W‖₂₁`（行范数）与 `‖W‖_F²` |
| [`MultiTaskLasso`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L2875) | L2875 | `l1_ratio=1` 的多任务 Lasso |
| [`LinearModelCV`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L1672) | L1672 | LassoCV/ElasticNetCV 的公共基类，用 `Path` + 并行 CV 搜 α |
| [`LassoCV`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L2037) / [`ElasticNetCV`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L2291) | L2037 / L2291 | 沿 `_alpha_grid` 生成的对数 α 网格做 K 折 CV |
| `MultiTaskElasticNetCV` / `MultiTaskLassoCV` | L3017 / L3237 | 多任务版本 |

`_alpha_grid`（[L102](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L102)）先算出使系数恰为 0 的 `alpha_max`（即 `max|Xᵀy|/(n·l1_ratio)`），再以 `eps` 为比率向小延伸 `n_alphas` 个点。

---

## 五、linear_model/_least_angle.py · LARS 系列

LARS（Least Angle Regression）以"等角"方式逐步纳入变量，能高效计算整条 Lasso 路径。底层 [`_lars_path_solver`](file:///workspace/sklearn/linear_model/_least_angle.py#L416) 由 [`lars_path`](file:///workspace/sklearn/linear_model/_least_angle.py#L68) 与 [`lars_path_gram`](file:///workspace/sklearn/linear_model/_least_angle.py#L258)（接受预计算 Gram）封装。

| 类 | 行号 | 说明 |
|----|------|------|
| [`Lars`](file:///workspace/sklearn/linear_model/_least_angle.py#L925) | L925 | 标准 LAR，`n_nonzero_coefs` 控制非零系数数上限 |
| [`LassoLars`](file:///workspace/sklearn/linear_model/_least_angle.py#L1215) | L1215 | 用 LARS 算法解 Lasso（路径与 CD 等价但顺序不同） |
| [`LarsCV`](file:///workspace/sklearn/linear_model/_least_angle.py#L1520) | L1520 | CV 选 LAR 的复杂度 |
| [`LassoLarsCV`](file:///workspace/sklearn/linear_model/_least_angle.py#L1836) | L1836 | CV 选 Lasso-Lars 的 α |
| [`LassoLarsIC`](file:///workspace/sklearn/linear_model/_least_angle.py#L2034) | L2034 | 用 AIC/BIC 信息准则（非 CV）选 α，省时 |

LARS 在 `n_features >> n_samples` 时比 CD 更稳，但对噪声更敏感。

---

## 六、linear_model/_logistic.py · LogisticRegression

### 6.1 类结构与目标

[`LogisticRegression`](file:///workspace/sklearn/linear_model/_logistic.py#L1008) 继承 `LinearClassifierMixin, SparseCoefMixin, BaseEstimator` 并混入 `CallbackSupportMixin`。1.8 起 `penalty` 被弃用，改由 `l1_ratio` 与 `C` 统一表达：`l1_ratio=0`→L2、`=1`→L1、`(0,1)`→ElasticNet、`C=inf`→无惩罚。

### 6.2 求解器兼容矩阵

[`_check_solver`](file:///workspace/sklearn/linear_model/_logistic.py#L82) 强制校验求解器与惩罚/对偶的兼容性。`fit`（[L1367](file:///workspace/sklearn/linear_model/_logistic.py#L1367)）的分派逻辑：

| solver | 支持的 l1_ratio | 多分类 | 实现路径 |
|--------|----------------|--------|----------|
| `lbfgs`（默认） | 0 | multinomial | scipy L-BFGS-B，[_logistic_regression_path:539](file:///workspace/sklearn/linear_model/_logistic.py#L539) |
| `newton-cg` | 0 | multinomial | 截断牛顿，[L638](file:///workspace/sklearn/linear_model/_logistic.py#L638) |
| `newton-cholesky` | 0 | multinomial | IRLS + Cholesky（复用 `NewtonCholeskySolver`），[L655](file:///workspace/sklearn/linear_model/_logistic.py#L655) |
| `liblinear` | 0 或 1 | 仅二分类 | 包装 `svm._base._fit_liblinear`，[L1512](file:///workspace/sklearn/linear_model/_logistic.py#L1512) |
| `sag` | 0 | multinomial | 随机平均梯度，[L1529](file:///workspace/sklearn/linear_model/_logistic.py#L1529) |
| `saga` | [0,1] | multinomial | SAGA，唯一支持 elasticnet 与 L1+multinomial |

### 6.3 多分类策略

`liblinear` 仅二分类，多分类需外层包 `OneVsRestClassifier`；其余求解器直接优化（带惩罚的）多项逻辑损失 `HalfMultinomialLoss`。核心路径函数 [`_logistic_regression_path`](file:///workspace/sklearn/linear_model/_logistic.py#L220) 在一组 `Cs` 上顺次拟合并返回系数路径，供 `LogisticRegressionCV`（[L1672](file:///workspace/sklearn/linear_model/_logistic.py#L1672)）做 CV 选 C。

---

## 七、linear_model/_stochastic_gradient.py · SGD 家族

### 7.1 类族全景

`BaseSGD`（[L87](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L87)）→ `BaseSGDClassifier`（[L522](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L522)）/ `BaseSGDRegressor`（[L1430](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L1430)）提供参数约束与训练骨架；具体预测器：

- [`SGDClassifier`](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L958)：默认 `loss='hinge'` 即线性 SVM，换 `log_loss` 即逻辑回归，支持 OvA 多分类。
- [`SGDRegressor`](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L1802)：默认 `squared_error`。
- [`SGDOneClassSVM`](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L2125)：混入 `OutlierMixin`，用 SGD 求解线性 One-Class SVM。
- 同包另有 `Perceptron`（[_perceptron.py]）、`PassiveAggressiveClassifier/Regressor`（[_passive_aggressive.py]），均为 `BaseSGD` 子类，仅固定损失与学习率。

### 7.2 损失函数表

`BaseSGDClassifier.loss_functions`（[L523](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L523)）映射字符串到 Cython 损失类：

| loss | 类 | 用途 |
|------|----|----|
| `hinge` | `Hinge(1.0)` | 线性 SVM |
| `squared_hinge` | `SquaredHinge` | 平方合页 |
| `perceptron` | `Hinge(0.0)` | 感知机损失 |
| `log_loss` | `CyHalfBinomialLoss` | 逻辑回归 |
| `modified_huber` | `ModifiedHuber` | 抗噪 + 概率估计 |
| `squared_error` | `CyHalfSquaredError` | 回归 |
| `huber` | `CyHuberLoss` | 抗噪回归 |
| `epsilon_insensitive` / `squared_epsilon_insensitive` | `EpsilonInsensitive` / `SquaredEpsilonInsensitive` | SVR 风格 |

### 7.3 _sgd_fast.pyx.tp 模板与训练流程

[_sgd_fast.pyx.tp](file:///workspace/sklearn/linear_model/_sgd_fast.pyx.tp) 是 Tempita 模板，构建期生成 `_sgd_fast.pyx`，再用 `NAME` 占位符生成 `_plain_sgd32` / `_plain_sgd64` 两套单/双精度实现（[L518](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L518) 的 `_get_plain_sgd_function` 按 dtype 选择）。

核心训练入口 [`fit_binary`](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L387) 调用 `_plain_sgd`（[L478](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L478)），参数涵盖损失函数、惩罚类型（`PENALTY_TYPES`，[L60](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L60)）、学习率类型（`LEARNING_RATE_TYPES`，[L51](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L51)）、`early_stopping` 验证回调等。多分类由 `_fit_multiclass`（[L793](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L793)）以 joblib 并行跑 OvA。

### 7.4 学习率与早停

学习率策略：`constant / optimal / invscaling / adaptive`，外加被动攻击式的 `pa1/pa2`。`optimal` 以 `t_` 计数自动衰减（理论最优步长由 `get_auto_step_size` 估算）。`early_stopping=True` 时按 `validation_fraction` 划出验证集，`_ValidationScoreCallback`（[L68](file:///workspace/sklearn/linear_model/_stochastic_gradient.py#L68)）在每轮后评分，连续 `n_iter_no_change` 轮无提升即停。

---

## 八、linear_model/_sag.py · SAG / SAGA

[`sag_solver`](file:///workspace/sklearn/linear_model/_sag.py#L87) 是 Ridge（`sag/saga` 求解器）与 LogisticRegression（`sag/saga` 求解器）共享的随机平均梯度实现。SAG 维护各样本梯度的"记忆和"——每次只重算一个样本的梯度并更新均值，从而以常数学习率获得线性收敛。`is_saga=True` 时切换为 SAGA：用无偏的随机梯度替换记忆项，并支持 L1（`beta` 参数）。

底层 [_sag_fast.pyx.tp](file:///workspace/sklearn/linear_model/_sag_fast.pyx.tp) 同样是 Tempita 模板，生成单/双精度版本。`loss` 可取 `log`（二项）、`multinomial`（多项）、`squared`（Ridge）。[`get_auto_step_size`](file:///workspace/sklearn/linear_model/_sag.py#L18) 用 `max_squared_sum`（X 各行平方和最大值）估算理论最优步长，因此 `fit` 会预计算 `row_norms(X).max()`（见 [_logistic.py:1530](file:///workspace/sklearn/linear_model/_logistic.py#L1530)）。

---

## 九、linear_model/_bayes.py · 贝叶斯回归

- [`BayesianRidge`](file:///workspace/sklearn/linear_model/_bayes.py#L26)：对系数 `w` 与精度 `α`（噪声）、`λ`（权重）均设 Gamma 先验，用 EM / 证据最大化迭代估计超参，预测附带 `std_`（标准差）。等价于带自动正则强度选择的岭回归。
- [`ARDRegression`](file:///workspace/sklearn/linear_model/_bayes.py#L467)：自动相关确定——对每个系数设独立的零均值高斯先验，先验方差由数据驱动，能将无关特征的方差压到接近 0，产生比 Lasso 更稀疏且概率化的解（计算量更大）。

---

## 十、鲁棒回归

| 类 | 行号 | 机制 |
|----|------|------|
| [`HuberRegressor`](file:///workspace/sklearn/linear_model/_huber.py#L129) | L129 | 对小残差用平方损失、大残差用线性损失（`epsilon` 阈值），通过 [`_huber_loss_and_gradient`](file:///workspace/sklearn/linear_model/_huber.py#L19) 交 L-BFGS 优化；同时学 `scale_` |
| [`RANSACRegressor`](file:///workspace/sklearn/linear_model/_ransac.py#L81) | L81 | 随机抽样一致性：反复抽最小样本子集拟合 → 用阈值判内点 → 保留内点最多的模型，最终在全体内点上重拟合；[`_dynamic_max_trials`](file:///workspace/sklearn/linear_model/_ransac.py#L47) 按当前内点率动态收敛抽样次数 |
| [`TheilSenRegressor`](file:///workspace/sklearn/linear_model/_theil_sen.py#L207) | L207 | 在所有子样本上做最小二乘，取系数的**空间中位数**（[`_spatial_median`](file:///workspace/sklearn/linear_model/_theil_sen.py#L80) 用 Weiszfeld 迭代）；`n_subsamples` 由 [`_breakdown_point`](file:///workspace/sklearn/linear_model/_theil_sen.py#L136) 决定 |
| [`QuantileRegressor`](file:///workspace/sklearn/linear_model/_quantile.py#L20) | L20 | 最小化 pinball loss，用 `scipy.optimize.linprog` 化为线性规划求解，直接拟合指定分位数 |

---

## 十一、linear_model/_glm · 广义线性模型

[`_GeneralizedLinearRegressor`](file:///workspace/sklearn/linear_model/_glm/glm.py#L44) 是 GLM 基类，目标为 `1/(2Σs)·Σ sᵢ·deviance(yᵢ, h(xᵢw)) + 0.5·α·‖w‖²`，其中 `h` 为逆链接函数。实现上直接复用 `sklearn._loss` 中已内置链接函数的 EDM 偏差损失，避免单独维护链接函数族。

| 类 | 行号 | 分布 / 链接 |
|----|------|------------|
| [`PoissonRegressor`](file:///workspace/sklearn/linear_model/_glm/glm.py#L514) | L514 | 泊松，对数链接，y 为计数 |
| [`GammaRegressor`](file:///workspace/sklearn/linear_model/_glm/glm.py#L662) | L662 | Gamma，对数链接，y 为正连续 |
| [`TweedieRegressor`](file:///workspace/sklearn/linear_model/_glm/glm.py#L803) | L803 | Tweedie（`power` 参数统一泊松/Gamma/正态等） |

求解器 `lbfgs / newton-cg / newton-cholesky`（[L81](file:///workspace/sklearn/linear_model/_glm/glm.py#L81)）。`newton-cholesky` 实现由 [`NewtonCholeskySolver`](file:///workspace/sklearn/linear_model/_glm/glm.py#L29) 提供（也被 LogisticRegression 复用）。

---

## 十二、路径函数族

正则化路径函数一次性返回系数随 α 变化的整条轨迹，是模型选择与可视化的基础：

| 函数 | 行号 | 算法 |
|------|------|------|
| [`lasso_path`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L241) | L241 | 坐标下降，`l1_ratio=1` |
| [`enet_path`](file:///workspace/sklearn/linear_model/_coordinate_descent.py#L479) | L479 | 坐标下降，任意 `l1_ratio` |
| [`lars_path`](file:///workspace/sklearn/linear_model/_least_angle.py#L68) | L68 | LARS |
| `lars_path_gram` | L258 | LARS（预计算 Gram） |
| `_logistic_regression_path` | [L220](file:///workspace/sklearn/linear_model/_logistic.py#L220) | 逻辑回归随 C 的路径 |

`enet_path` 内部按 α 从大到小 warm-start：上一 α 的解作为下一 α 的初值，使整条路径的总开销接近单次拟合。

---

## 十三、svm/ 模块

### 13.1 两套 C++ 库与 Cython 包装

`svm/` 通过四个 Cython 扩展包装底层 C++ 实现：

| Cython 文件 | 包装库 | 用途 |
|------------|--------|------|
| [_libsvm.pyx](file:///workspace/sklearn/svm/_libsvm.pyx) | libsvm | 稠密核 SVM |
| [_libsvm_sparse.pyx](file:///workspace/sklearn/svm/_libsvm_sparse.pyx) | libsvm | 稀疏核 SVM |
| [_liblinear.pyx](file:///workspace/sklearn/svm/_liblinear.pyx) | liblinear | 线性 SVM / 逻辑回归 |
| [_newrand.pyx](file:///workspace/sklearn/svm/_newrand.pyx) | — | libsvm 专用随机数 |

Python 侧 [`BaseLibSVM`](file:///workspace/sklearn/svm/_base.py#L86) 在 [`fit`](file:///workspace/sklearn/svm/_base.py#L171) 中按稀疏性分派到 `_dense_fit`（[L347](file:///workspace/sklearn/svm/_base.py#L347)）/ `_sparse_fit`，最终调用 `libsvm.fit(...)`（[L371](file:///workspace/sklearn/svm/_base.py#L371)），返回 `support_`、`support_vectors_`、`dual_coef_`、`intercept_` 等。`_impl` 字段（如 `c_svc`/`nu_svc`/`epsilon_svr`）映射到 libsvm 的 `svm_type` 枚举。

### 13.2 SVC / SVR（核 SVM）

- [`SVC`](file:///workspace/sklearn/svm/_classes.py#L623)：C-SVC，多分类用 one-vs-one；`fit` 时间 ≥ O(n²)，文档建议大数据改用 LinearSVC 或 SGDClassifier + Nystroem。
- [`SVR`](file:///workspace/sklearn/svm/_classes.py#L1190)：ε-SVR。
- 二分类时系数与截距符号会翻转（[BaseLibSVM.fit:303](file:///workspace/sklearn/svm/_base.py#L303)），内部仍存 `_dual_coef_`/`_intercept_` 原值。

### 13.3 NuSVC / NuSVR

[`NuSVC`](file:///workspace/sklearn/svm/_classes.py#L915) / [`NuSVR`](file:///workspace/sklearn/svm/_classes.py#L1385) 用 `nu ∈ (0,1]` 替代 C/ε，物理意义是"支持向量比例上限 + 训练误差比例下限"，便于直接控制模型复杂度与误差的权衡。

### 13.4 LinearSVC / LinearSVR（liblinear）

[`LinearSVC`](file:///workspace/sklearn/svm/_classes.py#L44) 不走 libsvm，而走 liblinear——专门为线性核优化，可扩展到百万样本。其 [`fit`](file:///workspace/sklearn/svm/_classes.py#L314) 调用 [`_fit_liblinear`](file:///workspace/sklearn/svm/_base.py#L1114)，由 [`_get_liblinear_solver_type`](file:///workspace/sklearn/svm/_base.py#L1057) 按 `penalty/loss/dual/multi_class` 组合选定 liblinear 求解器类型。`dual='auto'`（[L25](file:///workspace/sklearn/svm/_classes.py#L25)）按 `n_samples` vs `n_features` 自动选原/对偶。支持 `loss='hinge'/'squared_hinge'`、`penalty='l1'/'l2'`、`multi_class='ovr'/'crammer_singer'`。[`LinearSVR`](file:///workspace/sklearn/svm/_classes.py#L367) 同理，用 ε-insensitive / squared ε-insensitive 损失。

### 13.5 OneClassSVM

[`OneClassSVM`](file:///workspace/sklearn/svm/_classes.py#L1573) 混入 `OutlierMixin`，将原点视为"第二类"，在核空间中构造把大部分样本与原点分开的超平面，用于 novelty/anomaly 检测；`predict` 返回 +1（内点）/ -1（异常）。

### 13.6 _bounds.py · l1_min_c

[`l1_min_c`](file:///workspace/sklearn/svm/_bounds.py#L26) 计算 L1 惩罚下使模型非空的 C 下界：`C > l1_min_c` 时保证至少一个系数非零。公式为 `0.5/max|YᵀX|`（`squared_hinge`）或 `2.0/max|YᵀX|`（`log`），其中 `Y` 为 ±1 二值化标签。常用于 `LinearSVC(penalty='l1')` 与 `LogisticRegression(l1_ratio=1)` 的 C 网格起点。

### 13.7 核函数机制

`BaseLibSVM` 约束 `kernel ∈ {linear, poly, rbf, sigmoid, precomputed}` 或可调用对象（[L95](file:///workspace/sklearn/svm/_base.py#L95)）。`gamma` 可为 `'scale'`（默认，`1/(n_features·var)`）、`'auto'`（`1/n_features`）或浮点；`degree`/`coef0` 仅作用于 poly/sigmoid。`precomputed` 表示直接传入 `(n_samples, n_samples)` 核矩阵，`__sklearn_tags__` 据此设置 `pairwise=True`（[L166](file:///workspace/sklearn/svm/_base.py#L166)）。自定义核在 `_dense_fit` 中经 `_compute_kernel` 预计算后走 `precomputed` 分支（[L348-L352](file:///workspace/sklearn/svm/_base.py#L348)）。

---

## 十四、类关系与流程图

### 图 8-2：linear_model 类继承关系

```mermaid
classDiagram
    class BaseEstimator
    class LinearModel {
        +_decision_function X
        +predict X
        +_set_intercept offset
    }
    class LinearClassifierMixin {
        +decision_function X
        +predict X
        +_predict_proba_lr X
    }
    class SparseCoefMixin {
        +densify
        +sparsify
    }
    class RegressorMixin
    class ClassifierMixin
    class LinearRegression
    class Ridge
    class ElasticNet
    class Lasso
    class LogisticRegression
    class SGDClassifier

    BaseEstimator <|-- LinearModel
    LinearModel <|-- LinearRegression
    LinearModel <|-- Ridge
    LinearModel <|-- ElasticNet
    ElasticNet <|-- Lasso
    LinearClassifierMixin <|-- LogisticRegression
    SparseCoefMixin <|-- LogisticRegression
    BaseEstimator <|-- SGDClassifier
    LinearClassifierMixin <|-- SGDClassifier
    RegressorMixin <|-- LinearRegression
    RegressorMixin <|-- Ridge
    RegressorMixin <|-- ElasticNet
```

*`<\|--` 表示继承（含 Python 多重继承的 Mixin）。Lasso 复用 ElasticNet 的全部 `fit` 逻辑。*

### 图 8-3：Lasso 正则化路径

```mermaid
flowchart TD
    A([输入 X y]) --> B[计算 alpha_max 使系数为 0]
    B --> C[生成对数递减 alpha 网格 alpha_0..alpha_n]
    C --> D{遍历 alpha_i 从大到小}
    D --> E[w_i = 上一 alpha 的解 warm start]
    E --> F[坐标下降更新每个 w_j 软阈值]
    F --> G{dual_gap 小于 tol?}
    G -->|否| F
    G -->|是| H[记录 coef[:, i]]
    H --> D
    D -->|遍历完| I([输出整条系数路径])
```

### 图 8-4：SGD 训练流程

```mermaid
flowchart TD
    A([开始 epoch]) --> B[shuffle 样本顺序]
    B --> C{遍历每个样本 x_i y_i}
    C --> D[计算预测值 p_i = w.x_i + b]
    D --> E[计算损失梯度 dL/dp_i]
    E --> F[更新权重 w = w - lr * grad]
    F --> G[施加惩罚 软阈值或截断到 0]
    G --> H[更新截距 b]
    H --> C
    C -->|遍历完| I{early_stopping 且验证集无提升?}
    I -->|是| J([停止训练])
    I -->|否| K{达到 max_iter?}
    K -->|否| A
    K -->|是| J
```

### 图 8-5：SVM 核映射

```mermaid
flowchart LR
    A([原始空间 R^d 样本 x_i]) --> B{kernel 类型}
    B -->|linear| C1[直接内积 x_i.x_j]
    B -->|rbf| C2[高维无穷维特征隐式映射 exp  -gamma * 距离^2]
    B -->|poly| C3[多项式特征 d gamma coef0]
    B -->|sigmoid| C4[tanh gamma * x_i.x_j + coef0]
    B -->|precomputed| C5[用户预计算核矩阵 K]
    C1 --> D[核矩阵 K n x n]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    D --> E[libsvm 在核空间求解对偶 alpha_i]
    E --> F([决策 f x = sum alpha_i y_i K x_i x + b])
```

---

## 十五、入门案例

### 案例 1：LogisticRegression 在 iris 上多分类

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

X, y = load_iris(return_X_y=True)
# saga 支持 elasticnet；先标准化以加速随机梯度收敛
clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(solver="saga", l1_ratio=0.5, C=1.0, max_iter=2000),
)
clf.fit(X, y)
print("准确率:", clf.score(X, y))
print("非零系数占比:", (clf[-1].coef_ != 0).mean())
```

### 案例 2：Ridge vs Lasso 系数对比

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge, Lasso

X, y, coef_true = make_regression(
    n_samples=200, n_features=50, n_informative=5, coef=True, noise=5.0, random_state=0
)
ridge = Ridge(alpha=1.0).fit(X, y)
lasso = Lasso(alpha=1.0).fit(X, y)
print("真实非零特征:", int((coef_true != 0).sum()))
print("Lasso 非零系数:", int((lasso.coef_ != 0).sum()))   # 接近 5，体现稀疏性
print("Ridge 非零系数:", int((ridge.coef_ != 0).sum()))    # 50，几乎不全为 0
```

---

## 十六、本篇小结（总）

本篇从"超平面"这一统一几何隐喻出发，沿"目标函数 → 求解器 → 底层实现"三层剖析了 linear_model 与 svm 两大模块：

- **抽象统一**：所有线性模型共享 `LinearModel` 决策函数 `X @ coefᵀ + intercept`，差异仅在 `fit` 的目标与求解器。
- **求解器谱系**：闭式（SVD/Cholesky）、迭代（CG/lsqr/Newton）、随机（SGD/SAG/SAGA）三类求解器按数据规模与稀疏度自动分派，`auto` 是大多数场景的稳妥选择。
- **正则化三态**：L2 稳、L1 稀疏、ElasticNet 折中；L1 类模型普遍提供 `*_path` 路径函数与 CV/IC 变体。
- **性能下沉**：坐标下降（`_cd_fast.pyx`）、SGD（`_sgd_fast.pyx.tp`）、SAG/SAGA（`_sag_fast.pyx.tp`）走 Cython，并通过 Tempita 模板生成单/双精度双版本；SVM 底层完全委托 libsvm/liblinear。
- **选型速记**：小数据闭式（Ridge `cholesky`/LinearRegression `lstsq`）；中规模 L1 用 Lasso/LassoCV；大规模线性分类用 SGD 或 LinearSVC；非线性且样本 < 数万用核 SVC，更大则用 Nystroem + 线性模型近似。

### 关联阅读

- [03_核心API协议_base_pipeline.md](03_核心API协议_base_pipeline.md)：`BaseEstimator` + Mixin 体系是本篇类图的基础。
- [04_工具系统与验证机制.md](04_工具系统与验证机制.md)：`validate_data`、`_check_sample_weight`、`_param_validation` 在每个 `fit` 入口被调用。
- [06_模型选择与评估指标.md](06_模型选择与评估指标.md)：`LinearModelCV`、`RidgeCV`、`LogisticRegressionCV` 内部均使用 `check_cv` 与 scorer 工厂。
- [12_Cython性能扩展与构建系统.md](12_Cython性能扩展与构建系统.md)：`.pyx.tp` 模板机制、meson 构建、BLAS 绑定的工程细节。

---

> **AI 协作披露**：本文档由 AI 协助生成，基于对 scikit-learn 源码的实际阅读与分析。源码引用均指向真实文件路径，但部分描述可能需要人工复核。
