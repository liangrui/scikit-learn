# 12 · Cython 性能扩展与构建系统

## 本篇导读

scikit-learn 之所以能成为 Python 生态里最快的通用机器学习库之一，并不在于它的 Python 代码写得多精巧，而在于它把所有"算力密集"的热点路径都下沉到了 Cython / C / C++ 层，再用一套基于 Meson 的现代构建系统把它们组织成可分发的二进制扩展。本篇以 1.10.dev0（main 分支 commit 6b9e392）源码为依据，沿着"源码组织 → 模板生成 → 编译链接 → 线程协作 → 分发构建"的主线，完整剖析 scikit-learn 的性能引擎。

整条链路可以浓缩为一句话：**`.pyx`（含 `.pyx.tp` 模板）经 Tempita 预处理与 Cython 编译成 C/C++，再由 Meson 调用 C/C++ 编译器链接成 `.so`，运行时通过 OpenMP 并行 + BLAS 加速 + threadpoolctl 防止线程过度订阅**。这套机制让同一份源码能在 Linux/macOS/Windows 上产出一致的高性能扩展，并通过 `.pxd` 接口声明实现跨子包的 C 级共享。

### 核心结论速览

- **扩展规模**：源码树中实际存在 **53 个 `.pyx` 源文件**（分布在不同子模块），另有 **15 个 `.pyx.tp` Tempita 模板**在构建期生成等量的 `.pyx`，合计 **68 个 Cython 编译单元**；配套 **23 个源 `.pxd`** 接口声明文件 + 8 个由 `.pxd.tp` 生成的 `.pxd`。
- **构建系统 = Meson + meson-python**：顶层 [meson.build:1](file:///workspace/meson.build#L1) 声明 `c/cpp/cython` 三语言工程，[pyproject.toml:98](file:///workspace/pyproject.toml#L98) 指定 `build-backend = "mesonpy"`，构建依赖锁定 `cython>=3.1.2`、`meson-python>=0.17.1`、`numpy>=2`。
- **Cython 编译指令全局关闭安全检查**：[sklearn/meson.build:184](file:///workspace/sklearn/meson.build#L184) 统一设 `boundscheck/wraparound/initializedcheck/nonecheck=False`、`cdivision=True`，换取最大吞吐。
- **Cython 3.1+ 启用共享模块**：当 Cython≥3.1.0 时构建 `_cyutility` 共享扩展（[sklearn/meson.build:206](file:///workspace/sklearn/meson.build#L206)）并加 `--shared=sklearn._cyutility`，支持 free-threading（`-Xfreethreading_compatible=True`）。
- **`.pxd` 是跨子包 C 级契约**：如 [tree/_tree.pxd](file:///workspace/sklearn/tree/_tree.pxd#L1) 声明 `Tree` 类与 `Node` 结构体，被 `_classes.py` 与同目录其他 `.pyx` `cimport`；`utils/*.pxd` 被几乎全项目复用，因此 `utils` 子目录在 [sklearn/meson.build:251](file:///workspace/sklearn/meson.build#L251) 中被最早构建。
- **`.pyx.tp` 模板生成单/双精度双版本**：通过 `floating` 类型（`float`/`double`）分支，用一份模板产出 float32 与 float64 两套实现，避免手写重复代码。
- **OpenMP 可选、BLAS 必选**：OpenMP 经 `dependency('OpenMP', required: false)` 探测（[sklearn/meson.build:104](file:///workspace/sklearn/meson.build#L104)），缺失时降级为串行；BLAS 通过 `scipy.linalg.cython_blas` 间接绑定（[_cython_blas.pyx:3](file:///workspace/sklearn/utils/_cython_blas.pyx#L3)）。
- **macOS 多 OpenMP 库冲突靠环境变量规避**：[sklearn/__init__.py:56](file:///workspace/sklearn/__init__.py#L56) 设 `KMP_DUPLICATE_LIB_OK=True`，配合 `threadpoolctl>=3.5.0` 动态限制线程数。
- **外部 C/C++ 库静态链接**：libsvm（`libsvm-skl` 静态库，[svm/meson.build:13](file:///workspace/sklearn/svm/meson.build#L13)）、liblinear（`liblinear-skl`，[svm/meson.build:36](file:///workspace/sklearn/svm/meson.build#L36)）、MurmurHash3（[utils/meson.build:43](file:///workspace/sklearn/utils/meson.build#L43)）均以 `static_library` 编入扩展。
- **wheel 跨平台靠 cibuildwheel**：[build_wheels.sh](file:///workspace/build_tools/wheels/build_wheels.sh#L1) 在 macOS 上从 conda-forge 拉取 `llvm-openmp`，设 `SOURCE_DATE_EPOCH` 追求可复现构建。

### 概念图

![性能引擎隐喻](images/12_performance_engine.png)

> 把 scikit-learn 的性能栈想象成一台多级增压引擎：燃料是 NumPy 数组，第一级涡轮是 Cython（把 Python 热点编译成 C），第二级是 OpenMP 多线程与 BLAS 向量化的协同增压，排气歧管由 threadpoolctl 调节以避免"过增压"（线程过度订阅），最终通过 Meson 这条流水线装配成可在三大平台稳定运转的 `.so` 扩展模块。`.pxd` 是各缸体之间的密封接口契约，`.pyx.tp` 模板则是为不同标号燃料（float32/float64）定制缸套的模具。

---

## 一、Cython 扩展文件全景统计

### 1.1 `.pyx` 源文件分类

经对 `/workspace/sklearn/**/*.pyx` 的全量扫描，源码树中共有 **53 个 `.pyx` 源文件**（不含由 `.pyx.tp` 模板生成的 `.pyx`），按模块分布如下：

| 模块路径 | .pyx 文件 | 数量 | 编译后端 | 备注 |
|----------|-----------|------|----------|------|
| `tree/` | `_tree` / `_criterion` / `_splitter` / `_partitioner` / `_utils` | 5 | C++（`_tree`）/ C | 全部 `optimization=3`，决策树内核 |
| `cluster/` | `_dbscan_inner` / `_k_means_common` / `_k_means_lloyd` / `_k_means_elkan` / `_k_means_minibatch` / `_hierarchical_fast` | 6 | C++ / C | k-means 三变体 + 层次聚类，多数依赖 OpenMP |
| `cluster/_hdbscan/` | `_tree` / `_reachability` / `_linkage` | 3 | C++ | HDBSCAN 内核 |
| `ensemble/_hist_gradient_boosting/` | `_gradient_boosting` / `_binning` / `_predictor` / `histogram` / `splitting` / `common` | 6 | C | 直方图 GBDT 全套 |
| `ensemble/` | `_gradient_boosting` | 1 | C | 传统 GBDT |
| `linear_model/` | `_cd_fast` | 1 | C | 坐标下降（`_sag_fast`/`_sgd_fast` 来自模板） |
| `svm/` | `_libsvm` / `_libsvm_sparse` / `_liblinear` / `_newrand` | 4 | C++ | 包装 libsvm/liblinear |
| `neighbors/` | `_quad_tree` / `_partition_nodes` | 2 | C / C++ |（`_ball_tree`/`_kd_tree` 来自模板） |
| `metrics/` | `_pairwise_fast` | 1 | C | OpenMP 并行 |
| `metrics/cluster/` | `_expected_mutual_info_fast` | 1 | C | 互信息 |
| `utils/` | `_cython_blas` / `_fast_dict` / `_heap` / `_bitset` / `_isfinite` / `_random` / `sparsefuncs_fast` / `arrayfuncs` / `murmurhash` / `_sorting` / `_vector_sentinel` / `_openmp_helpers` / `_typedefs` | 13 | C / C++ | 全项目基础设施 |
| `decomposition/` | `_cdnmf_fast` / `_online_lda_fast` | 2 | C | NMF / 在线 LDA |
| `manifold/` | `_barnes_hut_tsne` / `_utils` | 2 | C | t-SNE Barnes-Hut |
| `preprocessing/` | `_csr_polynomial_expansion` / `_target_encoder_fast` | 2 | C | 稀疏多项式展开 / 目标编码 |
| `feature_extraction/` | `_hashing_fast` | 1 | C | 特征哈希 |
| `datasets/` | `_svmlight_format_fast` | 1 | C | svmlight 解析 |
| `__check_build/` | `_check_build` | 1 | C | 构建自检 |
| 顶层 | `_isotonic` | 1 | C | 保序回归 |

加上 15 个 `.pyx.tp` 模板在构建期生成的 `.pyx`（见第三节），运行时实际编译的 Cython 单元共 **68 个**。

### 1.2 模块分布可视化

```mermaid
flowchart LR
    subgraph TREE["tree/ 5个"]
        T1["_tree _criterion _splitter _partitioner _utils"]
    end
    subgraph CLUSTER["cluster/ 9个"]
        C1["_k_means_lloyd/elkan/minibatch/common"]
        C2["_dbscan_inner _hierarchical_fast"]
        C3["_hdbscan 3个"]
    end
    subgraph ENS["ensemble/ 7个"]
        E1["_hist_gradient_boosting 6个"]
        E2["_gradient_boosting"]
    end
    subgraph UTILS["utils/ 13个"]
        U1["_cython_blas _openmp_helpers _random"]
        U2["_heap _bitset _sorting _fast_dict"]
        U3["murmurhash arrayfuncs 等"]
    end
    subgraph SVM["svm/ 4个"]
        S1["_libsvm _libsvm_sparse _liblinear _newrand"]
    end
    subgraph OTHER["其他 15个"]
        O1["linear_model decomposition manifold"]
        O2["neighbors metrics preprocessing feature_extraction"]
    end
    UTILS --> |"被全项目 cimport"| TREE
    UTILS --> CLUSTER
    UTILS --> SVM
    UTILS --> ENS
```

> 上图揭示了一个关键事实：**`utils/` 是整个 Cython 体系的根基**——它的 `.pxd` 被几乎所有其他子包 `cimport`，因此构建顺序必须最早（见第五节）。

### 1.3 `.pxd` 接口声明文件

`.pxd` 文件是 Cython 的"头文件"，用于在多个 `.pyx` 之间共享 C 级类型声明、`cdef` 函数签名与 `extern` 声明。源码树中有 **23 个源 `.pxd`** + **8 个由 `.pxd.tp` 生成的 `.pxd`**，共 31 个。典型的依赖关系如下：

| .pxd 文件 | 声明内容 | 被谁 cimport |
|-----------|----------|--------------|
| [tree/_tree.pxd](file:///workspace/sklearn/tree/_tree.pxd#L1) | `Tree` 类、`ParentInfo` 结构体 | `_classes.py`、`_tree.pyx`、`ensemble/*` |
| [tree/_splitter.pxd](file:///workspace/sklearn/tree/_splitter.pxd#L1) | `Splitter` 类、`SplitRecord` | `_tree.pyx`、`_criterion.pyx` |
| [tree/_utils.pxd](file:///workspace/sklearn/tree/_utils.pxd#L1) | `Node` 结构体 | `_tree.pxd`、`_splitter.pxd` |
| [utils/_typedefs.pxd](file:///workspace/sklearn/utils/_typedefs.pxd#L1) | `float32_t`/`float64_t`/`intp_t` 等 | 几乎所有 `.pyx` |
| [utils/_cython_blas.pxd](file:///workspace/sklearn/utils/_cython_blas.pxd#L1) | BLAS 封装函数签名 | `linear_model`、`cluster`、`svm` |
| [utils/_openmp_helpers.pxd](file:///workspace/sklearn/utils/_openmp_helpers.pxd#L1) | OpenMP 锁/线程号 no-op 声明 | 所有 OpenMP 并行模块 |
| [metrics/_dist_metrics.pxd](file:///workspace/sklearn/metrics/_dist_metrics.pxd.tp#L1)（模板生成） | 距离度量 `DistanceMetric` | `cluster`、`neighbors`、`manifold` |

`_tree.pxd` 的开头展示了典型的"类型共享"模式——它从 `_typedefs`、`_splitter`、`_utils`、`_bitset` 多处 `cimport`，把分散的类型定义汇聚成一个可被 Python 层 `cimport` 的契约：

```cython
# sklearn/tree/_tree.pxd 开头
from sklearn.utils._typedefs cimport (
    float32_t, float64_t, intp_t, int32_t, uint8_t, uint32_t
)
from sklearn.tree._splitter cimport Splitter, SplitRecord
from sklearn.tree._utils cimport Node
from sklearn.utils._bitset cimport BITSET_DTYPE_C

cdef class Tree:
    cdef public intp_t n_features
    cdef Node* nodes        # 连续 C 数组存所有节点
    cdef float64_t* value
```

`_openmp_helpers.pxd` 则展示了一种"优雅降级"技巧：用 `cdef extern from *` 内联一段 C 代码，在 `_OPENMP` 未定义时把所有 OpenMP 调用宏替换成 no-op（[_openmp_helpers.pxd:7](file:///workspace/sklearn/utils/_openmp_helpers.pxd#L7)），使得上层 `.pyx` 可以无差别地调用 `omp_get_thread_num()` 而无需 `#ifdef`。

---

## 二、`.pxd` 接口声明机制

### 2.1 为什么需要 `.pxd`

Cython 编译 `.pyx` 时，若该模块需要 `cimport` 另一个模块的 C 级类型（`cdef class`、`struct`、`cdef` 函数），就必须能读到对方的 `.pxd`。这带来两个工程约束：

1. **构建顺序**：被依赖的 `.pxd` 必须先于依赖方可用。Meson 通过 `cython_tree` 列表（如 `utils_cython_tree`、`metrics_cython_tree`）显式 `fs.copyfile` 把 `.pxd` 拷到构建目录，并在 `subdir` 顺序中保证 `utils` 早于 `metrics`、`metrics` 早于 `cluster`（[sklearn/meson.build:248](file:///workspace/sklearn/meson.build#L248)）。
2. **跨子包 cimport 的全局可见性**：[sklearn/meson.build:191](file:///workspace/sklearn/meson.build#L191) 给 Cython 加了 `--include-dir meson.global_build_root()`，让 `cluster` 的 `.pyx` 能用全限定名 `from sklearn.metrics._dist_metrics cimport ...` 跨子包引用。

### 2.2 `cython_tree` 模式

每个子包的 `meson.build` 会构造一个 `*_cython_tree` 列表，把自己对外暴露的 `.pxd` 和 `__init__.py` 拷进构建目录。例如 [utils/meson.build:22](file:///workspace/sklearn/utils/meson.build#L22)：

```meson
utils_cython_tree = [
  sklearn_root_cython_tree,
  fs.copyfile('__init__.py'),
  fs.copyfile('_bitset.pxd'),
  fs.copyfile('_cython_blas.pxd'),
  fs.copyfile('_heap.pxd'),
  fs.copyfile('_openmp_helpers.pxd'),
  fs.copyfile('_random.pxd'),
  fs.copyfile('_sorting.pxd'),
  fs.copyfile('_typedefs.pxd'),
  fs.copyfile('_vector_sentinel.pxd'),
]
```

下游模块（如 `cluster/meson.build`）在 `py.extension_module(...)` 的源列表里把 `utils_cython_tree` 一并传入，确保编译时能在构建目录找到这些 `.pxd`。这套机制是 scikit-learn 跨子包 C 级复用的基石。

---

## 三、`.pyx.tp` Tempita 模板机制

### 3.1 为什么用模板

许多算法对 `float32` 与 `float64` 的逻辑完全一致，仅类型不同。若手写两份 `.pyx`，维护成本翻倍。scikit-learn 的解法是用 [Tempita](https://github.com/cython/cython/blob/master/Cython/Tempita.py) 模板（`.pyx.tp`）写一份源，构建期生成对应 `.pyx`，再由 Cython 编译器依据 `floating` 类型（`ctypedef float floating` 或 `ctypedef double floating`）展开成两套实现。

### 3.2 模板文件清单

经 Glob 扫描，共有 **15 个 `.pyx.tp`** + **1 个 `.pxi.tp`** + **8 个 `.pxd.tp`**：

| 模板文件 | 生成物 | 所在子包 |
|----------|--------|----------|
| `_loss/_loss.pyx.tp` | `_loss.pyx` | `_loss/` |
| `linear_model/_sag_fast.pyx.tp` | `_sag_fast.pyx` | `linear_model/` |
| `linear_model/_sgd_fast.pyx.tp` | `_sgd_fast.pyx` | `linear_model/` |
| `utils/_seq_dataset.pyx.tp` | `_seq_dataset.pyx` | `utils/` |
| `utils/_weight_vector.pyx.tp` | `_weight_vector.pyx` | `utils/` |
| `neighbors/_ball_tree.pyx.tp` | `_ball_tree.pyx` | `neighbors/` |
| `neighbors/_kd_tree.pyx.tp` | `_kd_tree.pyx` | `neighbors/` |
| `neighbors/_binary_tree.pxi.tp` | `_binary_tree.pxi` | `neighbors/`（被 `_ball_tree`/`_kd_tree` include） |
| `metrics/_dist_metrics.pyx.tp` + `.pxd.tp` | `_dist_metrics.pyx` / `.pxd` | `metrics/` |
| `metrics/_pairwise_distances_reduction/_base.pyx.tp` + `.pxd.tp` | `_base` | 距离归约 |
| `metrics/_pairwise_distances_reduction/_datasets_pair.pyx.tp` + `.pxd.tp` | `_datasets_pair` | 距离归约 |
| `metrics/_pairwise_distances_reduction/_middle_term_computer.pyx.tp` + `.pxd.tp` | `_middle_term_computer` | 距离归约 |
| `metrics/_pairwise_distances_reduction/_argkmin.pyx.tp` + `.pxd.tp` | `_argkmin` | k 近邻 |
| `metrics/_pairwise_distances_reduction/_radius_neighbors.pyx.tp` + `.pxd.tp` | `_radius_neighbors` | 半径近邻 |
| `metrics/_pairwise_distances_reduction/_argkmin_classmode.pyx.tp` | `_argkmin_classmode` | k 近邻分类模式 |
| `metrics/_pairwise_distances_reduction/_radius_neighbors_classmode.pyx.tp` | `_radius_neighbors_classmode` | 半径近邻分类模式 |

### 3.3 Tempita 处理器

模板处理由 [sklearn/_build_utils/tempita.py](file:///workspace/sklearn/_build_utils/tempita.py#L1) 完成，核心只有两个函数。它直接复用 `Cython.Tempita`，读模板、`Template(...).substitute()`、写输出：

```python
# sklearn/_build_utils/tempita.py
from Cython import Tempita as tempita

def process_tempita(fromfile, outfile=None):
    with open(fromfile, "r", encoding="utf-8") as f:
        template_content = f.read()
    template = tempita.Template(template_content)
    content = template.substitute()
    with open(outfile, "w", encoding="utf-8") as f:
        f.write(content)
```

顶层 [meson.build:45](file:///workspace/meson.build#L45) 用 `find_program` 把它注册为可执行程序，供各子包 `meson.build` 当作 `custom_target` 的 `command` 调用。

### 3.4 模板在 Meson 中的调用

以 [linear_model/meson.build:15](file:///workspace/sklearn/linear_model/meson.build#L15) 为例，`_sgd_fast` 与 `_sag_fast` 的构建分两步：

```mermaid
flowchart TD
    A[".pyx.tp 模板源文件"] -->|"tempita.py substitute"| B["生成 .pyx 文件"]
    B -->|"cython_gen.process"| C["Cython 编译为 .c"]
    C -->|"C 编译器"| D["编译为 .o"]
    D -->|"链接"| E[".so 扩展模块"]
    F[".pxd.tp 模板"] -->|"tempita.py"| G["生成 .pxd"]
    G --> B
```

```meson
# sklearn/linear_model/meson.build
foreach name: name_list    # ['_sgd_fast', '_sag_fast']
  pyx = custom_target(
    name + '_pyx',
    output: name + '.pyx',
    input: name + '.pyx.tp',
    command: [tempita, '@INPUT@', '-o', '@OUTDIR@'],
    depends: [linear_model_cython_tree, utils_cython_tree, _loss_cython_tree],
  )
  py.extension_module(
    name,
    cython_gen.process(pyx),
    subdir: 'sklearn/linear_model',
    install: true
  )
endforeach
```

注意代码中反复出现的 `TODO` 注释（[linear_model/meson.build:21](file:///workspace/sklearn/linear_model/meson.build#L21)）：理想情况下 `custom_target` 应直接放进 `py.extension_module` 的源列表，但因 [mesonbuild/meson#13212](https://github.com/mesonbuild/meson/issues/13212) 的依赖追踪缺陷，目前先用独立的 `custom_target` + `depends` 显式声明依赖。

### 3.5 `metrics/_pairwise_distances_reduction` 的复杂依赖

这个子模块是全项目 Cython 依赖最纠缠的部分（其 [meson.build:1](file:///workspace/sklearn/metrics/_pairwise_distances_reduction/meson.build#L1) 开头即有警告注释）。它的 7 个扩展之间存在多层 `cimport` 链：

```
_datasets_pair ← _base ← _middle_term_computer ← _argkmin / _radius_neighbors
                                              ← _argkmin_classmode / _radius_neighbors_classmode
```

每个 `.pyx.tp` 与 `.pxd.tp` 都是独立 `custom_target`，且 `.pyx` 的 `custom_target` 通过 `depends:` 列出它 `cimport` 的所有 `.pxd` target，确保生成顺序正确。

---

## 四、`_build_utils/` 构建工具

`sklearn/_build_utils/` 目录承载构建期辅助脚本，主要有两个：

### 4.1 `tempita.py`

如上节所述，负责把 `.pyx.tp` / `.pxd.tp` / `.pxi.tp` 模板展开成对应源文件。它被顶层 [meson.build:45](file:///workspace/meson.build#L45) 注册为 `find_program`，全项目共用一个实例。

### 4.2 `version.py`

[version.py](file:///workspace/sklearn/_build_utils/version.py#L1) 的职责极简：从 [sklearn/__init__.py](file:///workspace/sklearn/__init__.py#L45) 读取 `__version__` 字符串打印到 stdout，供 Meson 的 `run_command` 在配置期获取版本号。顶层 [meson.build:4](file:///workspace/meson.build#L4)：

```meson
project(
  'scikit-learn', 'c', 'cpp', 'cython',
  version: run_command('sklearn/_build_utils/version.py', check: true).stdout().strip(),
  ...
)
```

这样做的好处是版本号只在一处维护（`__init__.py` 的 `__version__ = "1.10.dev0"`），构建系统与运行时保持单一真相源。配合 [pyproject.toml:3](file:///workspace/pyproject.toml#L3) 的 `dynamic = ["version"]`，meson-python 会在打包时把该版本写入 wheel 元数据。

---

## 五、Meson 构建系统

### 5.1 顶层 `meson.build`

[顶层 meson.build](file:///workspace/meson.build#L1) 完成工程级配置：

- **三语言工程**：`'c', 'cpp', 'cython'`，分别对应 C 编译器、C++ 编译器、Cython 编译器。
- **编译器版本门槛**：GCC≥8.0、MSVC≥19.20（vc142，即 VS 2019，[meson.build:18](file:///workspace/meson.build#L18)）。
- **C 标准**：`c_std=c11`、`cpp_std=c++14`（[meson.build:8](file:///workspace/meson.build#L8)）。
- **全局告警抑制**：关闭 `-Wno-unused-but-set-variable` / `-Wno-conversion` 等，避免 Cython 生成的 C 代码噪音（[meson.build:29](file:///workspace/meson.build#L29)）。
- **libm 链接**：所有 C 代码链接 `-lm`（[meson.build:40](file:///workspace/meson.build#L40)）。
- **Python 安装**：用 `install_subdir('sklearn', install_dir: py.get_install_dir())` 一次性把所有 `.py` 拷到 site-packages（[meson.build:51](file:///workspace/meson.build#L51)），免去逐文件列举。

### 5.2 `sklearn/meson.build` 核心配置

这是构建系统的"大脑"，承担依赖探测、Cython 指令配置、子目录编排三重职责。

#### 5.2.1 依赖版本校验

仅在非交叉编译时校验（[sklearn/meson.build:22](file:///workspace/sklearn/meson.build#L22)）：

- Python ≥ 3.11
- Cython ≥ `_min_dependencies.py` 给出的下限（即 3.1.2）
- NumPy / SciPy 版本下限
- meson-python（若已安装）版本下限

#### 5.2.2 NumPy 头文件

[sklearn/meson.build:78](file:///workspace/sklearn/meson.build#L78) 通过运行 Python 取 `numpy.get_include()`，并定义 `NPY_NO_DEPRECATED_API=NPY_1_22_API_VERSION`（[sklearn/meson.build:101](file:///workspace/sklearn/meson.build#L101)），固定到 1.22 API 版本以避免 NumPy 升级时破坏已发布 SciPy 的编译。

#### 5.2.3 OpenMP 探测

```meson
openmp_dep = dependency('OpenMP', language: 'c', required: false)
```

`required: false` 意味着 OpenMP 缺失时构建继续，仅打印警告（[sklearn/meson.build:106](file:///workspace/sklearn/meson.build#L106)）。对 Apple Clang 还有额外逻辑：检查 `CPPFLAGS`/`CFLAGS`/`CXXFLAGS` 是否含 `-fopenmp`，避免误导性警告（[sklearn/meson.build:112](file:///workspace/sklearn/meson.build#L112)）。下游模块按需把这个 `openmp_dep` 传给具体扩展。

#### 5.2.4 Cython 编译指令

这是性能调优的核心（[sklearn/meson.build:184](file:///workspace/sklearn/meson.build#L184)）：

```meson
scikit_learn_cython_args = [
  '--depfile',
  '-X language_level=3', '-X boundscheck=' + boundscheck, '-X wraparound=False',
  '-X initializedcheck=False', '-X nonecheck=False', '-X cdivision=True',
  '-X profile=False',
  '--include-dir', meson.global_build_root(),
]
```

| 指令 | 作用 | 性能影响 |
|------|------|----------|
| `boundscheck=False` | 关闭数组越界检查 | 热点循环大幅提速 |
| `wraparound=False` | 关闭负索引 | 同上 |
| `initializedcheck=False` | 不检查内存视图是否初始化 | 减少分支 |
| `nonecheck=False` | 不检查对象是否 None | 减少分支 |
| `cdivision=True` | 用 C 除法（不抛 ZeroDivisionError） | 避免 Python 异常机制 |
| `language_level=3` | Python 3 语义 | — |
| `--depfile` | 生成依赖文件 | 增量编译正确性 |

`boundscheck` 受环境变量 `SKLEARN_ENABLE_DEBUG_CYTHON_DIRECTIVES` 控制（[sklearn/meson.build:166](file:///workspace/sklearn/meson.build#L166)），调试时可设为 `True`。

#### 5.2.5 Cython 3.1+ 共享模块与 free-threading

当 Cython≥3.1.0 时（[sklearn/meson.build:195](file:///workspace/sklearn/meson.build#L195)）：

- 加 `-Xfreethreading_compatible=True`，使扩展兼容 PEP 703 free-threading（no-GIL）Python。
- 用 `--generate-shared` 构建一个 `_cyutility` 扩展，再通过 `--shared=sklearn._cyutility` 让所有扩展共享同一份 Cython 运行时工具代码，减少二进制体积与符号冲突。

#### 5.2.6 两个 generator

```meson
cython_gen = generator(cython_program,
  arguments: cython_args + ['@INPUT@', '--output-file', '@OUTPUT@'],
  output: '@BASENAME@.c', depfile: '@BASENAME@.c.dep')

cython_gen_cpp = generator(cython_program,
  arguments: cython_args + ['--cplus', '@INPUT@', '--output-file', '@OUTPUT@'],
  output: '@BASENAME@.cpp', depfile: '@BASENAME@.cpp.dep')
```

`cython_gen` 产出 `.c`（用 C 编译器），`cython_gen_cpp` 加 `--cplus` 产出 `.cpp`（用 C++ 编译器，用于需要 STL 或 C++ 库的场景，如 `_fast_dict`、`_vector_sentinel`、libsvm 包装等）。下游用 `cython_gen.process('foo.pyx')` 或 `cython_gen_cpp.process('foo.pyx')` 触发。

#### 5.2.7 子目录构建顺序

[sklearn/meson.build:248](file:///workspace/sklearn/meson.build#L248) 的 `subdir` 顺序并非字母序，而是按 Cython 依赖拓扑排列：

```
__check_build → _loss → utils → metrics → cluster → datasets →
decomposition → ensemble → feature_extraction → linear_model →
manifold → neighbors → preprocessing → svm → tree
```

注释明确说明：`utils` 必须早，因为大量模块 `cimport` 它的 `.pxd`；`metrics` 必须早于 `cluster`，因为 `cluster` `cimport` `metrics` 的 `.pxd`（[sklearn/meson.build:252](file:///workspace/sklearn/meson.build#L252)）。

### 5.3 构建流程总览

```mermaid
flowchart TD
    A["meson.build 配置"] --> B["依赖探测: OpenMP/NumPy/SciPy/Cython"]
    B --> C{"有 .pyx.tp 模板?"}
    C -->|"是"| D["tempita.py 生成 .pyx/.pxd"]
    C -->|"否"| E["直接用源 .pyx"]
    D --> E
    E --> F["cython_gen / cython_gen_cpp 编译"]
    F --> G["生成 .c / .cpp"]
    G --> H["C/C++ 编译器"]
    H --> I["生成 .o 目标文件"]
    I --> J{"需链接外部 C/C++ 库?"}
    J -->|"是 libsvm/liblinear"| K["static_library 静态库"]
    J -->|"否"| L["直接链接"]
    K --> L
    L --> M[".so 扩展模块"]
    M --> N["install 到 site-packages/sklearn/"]
```

### 5.4 模块级 `meson.build` 的两种模式

**模式一：元数据字典遍历**。当多个扩展共享相同结构时，用一个 dict 描述差异再 `foreach`。如 [tree/meson.build:1](file:///workspace/sklearn/tree/meson.build#L1)：

```meson
tree_extension_metadata = {
  '_tree':    {'sources': [cython_gen_cpp.process('_tree.pyx')], 'override_options': ['optimization=3']},
  '_splitter':{'sources': [cython_gen.process('_splitter.pyx')], 'override_options': ['optimization=3']},
  ...
}
foreach ext_name, ext_dict : tree_extension_metadata
  py.extension_module(ext_name, [ext_dict.get('sources'), utils_cython_tree], ...)
endforeach
```

`override_options: ['optimization=3']` 强制 `-O3`，因为决策树分裂点是性能热点。

**模式二：`link_with` 静态库**。如 [svm/meson.build:13](file:///workspace/sklearn/svm/meson.build#L13) 先把 libsvm 源码编成 `libsvm-skl` 静态库，再把 `_libsvm.pyx` 编译出的对象与它链接：

```meson
libsvm_skl = static_library('libsvm-skl', ['src/libsvm/libsvm_template.cpp'])
py.extension_module('_libsvm', [cython_gen.process('_libsvm.pyx'), utils_cython_tree],
  include_directories: [newrand_include, libsvm_include],
  link_with: libsvm_skl, ...)
```

---

## 六、外部 C/C++ 库包装

scikit-learn 不重复造轮子，对成熟的 C/C++ 库采用"vendor 源码 + 静态链接 + Cython 包装"策略。

### 6.1 libsvm / liblinear（SVM）

`sklearn/svm/src/` 下 vendor 了 libsvm 与 liblinear 的 C++ 源码：

- **libsvm**：`src/libsvm/libsvm_template.cpp` 编成 `libsvm-skl` 静态库（[svm/meson.build:13](file:///workspace/sklearn/svm/meson.build#L13)），被 `_libsvm.pyx`（稠密 SVM）与 `_libsvm_sparse.pyx`（稀疏 SVM）共享链接。
- **liblinear**：`src/liblinear/linear.cpp` + `tron.cpp` 编成 `liblinear-skl`（[svm/meson.build:36](file:///workspace/sklearn/svm/meson.build#L36)），被 `_liblinear.pyx`（线性 SVM / 逻辑回归）链接。
- **newrand**：`src/newrand/` 提供线程安全的随机数生成，`_newrand.pyx` 包装后供 SVM 内部使用（[svm/meson.build:5](file:///workspace/sklearn/svm/meson.build#L5)）。

所有 SVM 扩展用 `cython_gen_cpp`（C++ 后端）编译，`include_directories` 同时指向 `newrand` 与 `libsvm`/`liblinear` 头文件。

### 6.2 MurmurHash3（特征哈希）

[utils/meson.build:43](file:///workspace/sklearn/utils/meson.build#L43) 把 `src/MurmurHash3.cpp` 直接列入 `murmurhash` 扩展的源列表（无需单独静态库）：

```meson
'murmurhash': {
    'sources': [cython_gen.process('murmurhash.pyx'), 'src' / 'MurmurHash3.cpp'],
},
```

`murmurhash.pyx` 包装了 `MurmurHash3_x86_32` / `MurmurHash3_x86_128` 等函数，供 `feature_extraction/_hashing_fast.pyx` 与 `FeatureHasher` 使用。这是非加密哈希，速度快、分布均匀，适合特征哈希场景。

### 6.3 BLAS（经 SciPy 间接绑定）

scikit-learn 不直接链接 BLAS 库，而是通过 SciPy 的 `cython_blas` 桥接。[_cython_blas.pyx:3](file:///workspace/sklearn/utils/_cython_blas.pyx#L3)：

```cython
from scipy.linalg.cython_blas cimport sdot, ddot, sasum, dasum, ...
include "sklearn/utils/_blas_int.pxi"
```

`s*` 前缀是单精度（float32）、`d*` 前缀是双精度（float64）。`_cython_blas.pyx` 用 `floating` 类型分支在两者间选择：

```cython
cdef floating _dot(int n, const floating *x, int incx, const floating *y, int incy) noexcept nogil:
    if floating is float:
        return sdot(&n_, <float *> x, &incx_, <float *> y, &incy_)
    else:
        return ddot(&n_, <double *> x, &incx_, <double *> y, &incy_)
```

所有函数都标 `noexcept nogil`，可在 OpenMP 并行区无 GIL 调用。

**ILP64 兼容**：[utils/meson.build:1](file:///workspace/sklearn/utils/meson.build#L1) 用 `cython.compiles(...)` 探测 SciPy 是否导出 `blas_int` 类型（64 位整数 BLAS），据此用 `configure_file` 从 `_blas_int.pxi.in` 生成 `_blas_int.pxi`——若 SciPy 支持则 `from scipy.linalg.cython_blas cimport blas_int`，否则 `ctypedef int blas_int` 回退到 32 位。

---

## 七、OpenMP / BLAS 线程模型与 threadpoolctl

### 7.1 三层并行陷阱

scikit-learn 运行时同时存在三层并行：

1. **joblib 进程/线程并行**：上层估计器（如 `RandomForestClassifier.fit`）用 `joblib.Parallel` 并行训练多棵树。
2. **OpenMP 线程并行**：Cython 内核（如 `_k_means_lloyd`、`_pairwise_fast`）用 `prange` 在 C 层并行。
3. **BLAS 线程并行**：MKL/OpenBLAS 内部对矩阵乘法自动多线程。

若三层都按 CPU 核数开满，会出现**线程过度订阅**（oversubscription），反而拖慢速度。

### 7.2 threadpoolctl 动态调节

scikit-learn 依赖 `threadpoolctl>=3.5.0`（[pyproject.toml:14](file:///workspace/pyproject.toml#L14)）。它在运行时能查询并限制 BLAS 与 OpenMP 运行时的线程数。典型用法是在进入 OpenMP 并行区前，用 `threadpoolctl.threadpool_limits(limit=1)` 把内层 BLAS 限制为单线程，避免嵌套并行。这套机制让上层"手动"管理线程数，弥补编译期无法预知运行环境的缺陷。

### 7.3 macOS 多 OpenMP 库冲突规避

macOS 上一个常见崩溃：Python 解释器（conda 版自带 Intel OpenMP）与 scikit-learn 链接的 libomp 同时加载，触发 "OMP Error: Initialization failed"。[sklearn/__init__.py:48](file:///workspace/sklearn/__init__.py#L48) 的注释解释了对策：

```python
# On OSX, we can get a runtime error due to multiple OpenMP libraries loaded
# simultaneously. This can happen for instance when calling BLAS inside a
# prange. Setting the following environment variable allows multiple OpenMP
# libraries to be loaded.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

# Workaround issue discovered in intel-openmp 2019.5
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
```

- `KMP_DUPLICATE_LIB_OK=True`：允许同一进程加载多份 Intel OpenMP 运行时。
- `KMP_INIT_AT_FORK=FALSE`：规避 intel-openmp 2019.5 在 fork 后的初始化 bug。

配合 Windows wheel 的 `_distributor_init`（[sklearn/__init__.py:62](file:///workspace/sklearn/__init__.py#L62) 注释）预加载 `vcomp`，确保 OpenMP DLL 在导入子模块前就位。

### 7.4 线程模型图解

```mermaid
flowchart TD
    A["Python 主线程 GIL"] --> B["joblib.Parallel 上层并行"]
    B --> C["Cython prange OpenMP 并行区 释放 GIL"]
    C --> D["_cython_blas 调用 BLAS Fortran"]
    D --> E["BLAS 内部线程池 MKL/OpenBLAS"]
    F["threadpoolctl"] -.->|"限制线程数"| C
    F -.->|"限制线程数"| E
    G["KMP_DUPLICATE_LIB_OK=True"] -.->|"允许重复加载 OpenMP"| E
    C -->|"noexcept nogil"| H["纯 C 计算 无 GIL 开销"]
```

---

## 八、Array API 兼容

### 8.1 vendor 的 array-api-compat

scikit-learn 在 [sklearn/externals/array_api_compat/](file:///workspace/sklearn/externals/array_api_compat/__init__.py#L1) vendor 了 [array-api-compat](https://github.com/data-apis/array-api-compat) 库，包含对 NumPy、CuPy、PyTorch、Dask 四个数组后端的适配层。这样无需强依赖这些库即可支持 Array API 标准。

[sklearn/utils/_array_api.py:18](file:///workspace/sklearn/utils/_array_api.py#L18) 导入并复用：

```python
from sklearn.externals import array_api_compat
from sklearn.externals.array_api_compat import numpy as np_compat
```

### 8.2 支持的数组库

`_array_api.py` 通过 `array_namespace()` 统一获取输入数组的命名空间，从而让同一份 Python 代码能在 GPU（CuPy/PyTorch）或分布式（Dask）后端上运行。Cython 内核仍只接受 NumPy 数组（通过 `np.asarray` 转换），但纯 Python 估计器路径已逐步迁移到 Array API，为未来 GPU 加速铺路。

> 注意：Cython 扩展本身不直接支持 Array API 数组——它们仍以 `const floating[::1]` memoryview 形式接收 NumPy 连续内存。Array API 兼容主要作用于 Python 层算法与 `get_config()["array_api_dispatch"]` 开关控制的分发逻辑。

---

## 九、构建产物验证：`__check_build`

`sklearn/__check_build/` 是一个极简的自检模块。[_check_build.pyx](file:///workspace/sklearn/__check_build/_check_build.pyx#L1) 全文只有：

```cython
def check_build():
    return
```

它的存在意义不在功能，而在"能否成功 import"——[sklearn/__init__.py:69](file:///workspace/sklearn/__init__.py#L69) 在导入早期就 `from sklearn import __check_build`：

```python
from sklearn import __check_build, _distributor_init  # noqa
```

若编译失败或 `.so` 缺失，这行会立即抛 `ImportError`，给出明确诊断而非让用户在后续调用某估计器时才遇到晦涩错误。其 [meson.build](file:///workspace/sklearn/__check_build/meson.build#L1) 用标准 `cython_gen.process` 编译，无任何特殊依赖，是最简单的扩展构建样例。构建顺序上它被放在第一位（[sklearn/meson.build:248](file:///workspace/sklearn/meson.build#L248)），确保自检最早可用。

---

## 十、spin 命令

[spin](https://github.com/scientific-python/spin) 是 Scientific Python 社区开发的开发期任务运行器，scikit-learn 在 [pyproject.toml:277](file:///workspace/pyproject.toml#L277) 配置：

```toml
[tool.spin]
package = "sklearn"

[tool.spin.commands]
"Build" = [
  "spin.cmds.pip.install",     # spin install
  "spin.cmds.meson.test",      # spin test
  ".spin/cmds.py:clean",       # spin clean（自定义）
]
"Documentation" = [
  "spin.cmds.meson.docs"       # spin docs
]
```

- **`spin install`**：用 `spin.cmds.pip.install`，走 pip + meson-python 可编辑安装（`pip install -e --no-build-isolation`），改动源码后重新 import 即触发增量重编译。
- **`spin test`**：用 `spin.cmds.meson.test`，先确保构建最新再跑 pytest。
- **`spin docs`**：用 `spin.cmds.meson.docs` 构建 Sphinx 文档。
- **`spin clean`**：自定义命令，定义在 [.spin/cmds.py](file:///workspace/.spin/cmds.py#L1)。它卸载已安装的 scikit-learn 并删除默认 Meson 构建目录 `build/cp{major}{minor}`，主要在切换 NumPy 主版本（如 numpy<2 → numpy≥2）导致编译缓存失效时使用。

`spin` 的优势是把"构建-测试-文档"统一在 meson 生态下，避免维护 setup.py 与 Makefile 两套逻辑。

---

## 十一、wheel 跨平台构建

### 11.1 cibuildwheel 流程

[build_tools/wheels/build_wheels.sh](file:///workspace/build_tools/wheels/build_wheels.sh#L1) 是 CI 上构建官方 wheel 的入口：

```bash
export SOURCE_DATE_EPOCH=$(git log -1 --pretty=%ct)
export PYTHONHASHSEED=0
python -m pip install cibuildwheel
python -m cibuildwheel --output-dir wheelhouse
```

- **可复现构建**：设 `SOURCE_DATE_EPOCH`（最后一次提交的时间戳）与 `PYTHONHASHSEED=0`，追求字节级可复现（[build_wheels.sh:6](file:///workspace/build_tools/wheels/build_wheels.sh#L6)）。
- **cibuildwheel**：在 CI 矩阵中为每个平台（linux manylinux、macos universal2、windows）构建对应 wheel，并通过 `CIBW_BUILD` 等环境变量控制目标。

### 11.2 macOS OpenMP 处理

macOS 系统不带 OpenMP，脚本从 conda-forge 拉取 `llvm-openmp` 11.1.0（[build_wheels.sh:35](file:///workspace/build_tools/wheels/build_wheels.sh#L35)）：

```bash
if [[ "$CIBW_BUILD" == *-macosx_arm64 ]]; then
    export MACOSX_DEPLOYMENT_TARGET=12.0
    OPENMP_URL=".../llvm-openmp-11.1.0-hf3c4609_1.tar.bz2"
else
    export MACOSX_DEPLOYMENT_TARGET=10.9
    OPENMP_URL=".../llvm-openmp-11.1.0-hda6cdc1_1.tar.bz2"
fi
conda create -n build $OPENMP_URL
export CPPFLAGS="$CPPFLAGS -Xpreprocessor -fopenmp"
export CFLAGS="$CFLAGS -I$PREFIX/include"
export LDFLAGS="$LDFLAGS -Wl,-rpath,$PREFIX/lib -L$PREFIX/lib -lomp"
```

注意 arm64 与 x86_64 用不同的 OpenMP 包，且 arm64 部署目标设为 12.0（与 SciPy 一致，避免内核恐慌）。arm64 wheel 在 x86 CI 实例上交叉编译（`PYTHON_CROSSENV=1`）。`-Xpreprocessor -fopenmp` 是 Apple Clang 的 OpenMP 触发方式（不同于 GCC/Clang 的 `-fopenmp`）。

### 11.3 许可证检查

`build_tools/wheels/check_license.py` 在 wheel 打包后校验所有第三方源码（libsvm、liblinear、MurmurHash3、array-api-compat 等）的许可证兼容性，确保 BSD-3-Clause 主体不被污染。

---

## 本篇小结

scikit-learn 的性能引擎是一个分层协作的精密系统：

1. **源码层**：53 个 `.pyx` + 15 个 `.pyx.tp` 模板，覆盖决策树、聚类、SVM、GBDT、近邻、度量等全部计算密集路径；`.pxd` 接口声明实现跨子包 C 级类型共享。
2. **模板层**：Tempita 把 `floating` 类型参数化，用一份模板产出 float32/float64 双版本，杜绝重复代码。
3. **构建层**：Meson 统一编排 C/C++/Cython 三语言，全局关闭安全检查指令换取吞吐，用 `generator` + `custom_target` 串联模板展开与编译，用 `cython_tree` 显式管理 `.pxd` 依赖拓扑。
4. **运行时层**：OpenMP 在 Cython 内核并行、BLAS 经 SciPy 间接加速、threadpoolctl 与 `KMP_DUPLICATE_LIB_OK` 防止线程过度订阅与 macOS 库冲突。
5. **分发层**：cibuildwheel 跨平台产出 wheel，macOS 单独处理 OpenMP，`__check_build` 在导入期自检编译正确性。

这套体系的核心设计哲学是：**把性能交给编译期（Cython→C）、把灵活性留给运行期（Python 估计器）、把兼容性压到构建期（Meson + cibuildwheel）**。理解了这条链路，再读任何 scikit-learn 估计器的 Cython 内核都能快速定位"热点在哪、并行怎么开、依赖谁先编译"。

## 关联阅读

- [02_整体架构与模块依赖.md](02_整体架构与模块依赖.md)——理解 scikit-learn 的整体分层与模块依赖全景。
- [07_决策树与集成学习.md](07_决策树与集成学习.md)——`_tree.pyx` / `_criterion.pyx` 等 Cython 内核的算法实现细节。
- [08_线性模型与SVM.md](08_线性模型与SVM.md)——`_cd_fast.pyx`、`_libsvm.pyx` 对 libsvm/liblinear 的包装细节。
- [09_聚类与降维.md](09_聚类与降维.md)——`_k_means_*.pyx`、`_barnes_hut_tsne.pyx` 的 OpenMP 并行策略。

---

> **AI 协作披露**：本文档由 AI 协助生成，基于对 scikit-learn 源码的实际阅读与分析。源码引用均指向真实文件路径，但部分描述可能需要人工复核。

> 本篇基于 scikit-learn 1.10.dev0（main 分支 commit 6b9e392）源码。此 pull request 包含由 AI 协助编写的代码/文档，尚未经过人工审核。
