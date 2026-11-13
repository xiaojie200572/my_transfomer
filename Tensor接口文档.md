# Tensor 接口文档

> 本文档是 `src/transformer/Tensor.java` 的实现契约：写代码时照此实现，
> 写完后按第八节的自测清单逐条验收。维度符号约定与《规划.md》一致。

---

## 0. 定位

Tensor 是整个项目"数"的载体——后续所有模块（Linear、Attention、Block、GPT）的
**参数、激活值、梯度** 全是它。相当于手写一个迷你 `torch.Tensor`。

```
Tensor（地基）
  └─ Ops 的函数签名依赖它
       └─ Linear / CausalSelfAttention / FeedForward 由 Ops 组成
            └─ GPT 由 Block 组成
```

## 1. 设计原则（铁律）

1. **data 与 grad 双线分离**：
   - `data`（参数类）只在**初始化时写一次**，训练期**只有 AdamW 改它**；
   - `grad` 由 `zeroGrad()` 清零、由各算子 backward `+=` 累加；
   - **任何清梯度路径都不需要、也不允许碰 data。**
2. **一维行主序存储**：`float[]` 连续内存，逻辑下标 `(i,j,k)` → 物理 `i*S1*S0 + j*S0 + k`（S 为各维大小）。
3. **梯度缓冲由 `zeroGrad()` 自己分配**：依赖 Java `new float[n]` 自动全零的特性，首次调用分配、之后原地清零。
4. **`zeros` 不承担训练期职责**，只是语义清晰的初始化工厂（bias、掩码、测试数据）。
5. **热点循环不用 varargs 索引**（`get`/`set` 每次调用要创建 int 数组），用 `flatIndex` 或手算下标直取 `data`。

---

## 2. 字段

```java
public final int[]   shape;   // 形状，创建后不变
public final float[] data;    // 数值本体，行主序，长度 = size()
public       float[] grad;    // 梯度，与 data 逐元素对应；首次 zeroGrad() 前为 null
```

| 字段 | 谁写 | 时机 |
|------|------|------|
| `shape` | 构造器 | 创建时，之后只读 |
| `data`（参数类） | `randn`/`zeros` 初始化一次；**AdamW 每步一次** | 训练期仅此一处 |
| `data`（激活类） | forward 各算子 | 每步重算，用完丢弃 |
| `grad` | `zeroGrad()` 清零；backward 各算子 `+=` | 每步 |

> **标量约定**：loss 等标量用 shape `[1]` 表示（不引入 0 维，简化实现）。

---

## 3. 方法详解

### 3.1 创建类

```java
public Tensor(int... shape)
```
- **行为**：记录 shape，`data = new float[总元素数]`（Java 自动全零），`grad = null`。
- **用途**：给激活值占位；其他工厂的底层。
- **校验**：至少 1 维，且每维 ≥ 1，否则抛 `IllegalArgumentException`。

```java
public static Tensor zeros(int... shape)
```
- **行为**：`new Tensor(shape)`——功能上与构造器**等价**（数组本来就自动全零）。
- **存在意义**：表达意图——"我要的就是全零"。
- **真实用途清单**（诚实版，不承担训练期职责）：

| 用途 | 场景 |
|------|------|
| 偏置初始化 | `b = Tensor.zeros(dOut)`（bias 必须零起点，权重必须随机） |
| 固定缓冲 | 因果掩码、AdamW 的 m/v 状态（也可用普通 float[]） |
| 单测造数据 | 手工摆已知矩阵验证 matMul 等 |

```java
public static Tensor randn(float scale, int... shape)
public static void seed(long seed)   // 可选：固定随机种子，实验可复现
```
- **行为**：每个元素 ~ N(0,1) × scale；`seed()` 固定内部共享 `Random`。
- **用途**：**初始化所有需要随机性的参数**（各种 w）。
- **为什么高斯而非全零**：打破对称性——全零（或全同）权重使同层神经元输出与梯度完全相同，永远学成一样。
- **为什么 scale ≈ 0.02**：GPT 惯例，小初值让深层堆叠时激活幅度不爆炸，起步稳定。
- **为什么需要 seed**：GradCheck、对比实验要求两次运行产生同一组初始权重。

### 3.2 查询类

```java
public int size()
```
- **行为**：返回元素总数 = 各维乘积。
- **用途**：循环边界、形状校验、统计参数量（所有参数 size 求和）。

```java
public int flatIndex(int... idx)
```
- **行为**：逻辑索引 → 物理下标：`idx[0]*S1*S0 + idx[1]*S0 + ... + idx[n-1]`
  （从后往前累乘各维大小）。
- **例**：shape `[2,3]`，`flatIndex(1,2)` = 1×3+2 = 5 → `data[5]`。
- **用途**：`get`/`set` 的内部实现；**暴露出来供热点循环**——循环外算一次行基址，循环内 `data[base + j]` 直取，避免 varargs 开销。
- **校验**：idx 维数与 shape 相同且各维不越界，否则抛异常。

```java
public float get(int... idx)
```
- **行为**：`data[flatIndex(idx)]`。
- **用途**：单测、调试、小规模验证。**热点路径禁用**（见铁律 5）。

### 3.3 修改类

```java
public void set(float v, int... idx)
```
- **行为**：`data[flatIndex(idx)] = v`。
- **⚠️ Java 语法坑**：varargs 只能是**最后一个**参数，所以值在前、索引在后——
  写成 `set(int... idx, float v)` 无法编译。
- **用途**：单测构造已知小矩阵。注意它写的是 `data`，**与 grad 无关**。

### 3.4 训练类

```java
public void zeroGrad()
```
- **行为**：
  ```java
  if (grad == null) grad = new float[data.length];  // 首次：自动全零
  else              Arrays.fill(grad, 0f);          // 之后：原地清零
  ```
- **不动 data。** 不新建数组（之后每次）。
- **调用约定**：**Trainer 每步开头对所有参数调用** → backward 开始时 grad 必然
  已分配且干净 → 各算子 backward 里**无需判 null**，直接 `p.grad[i] += ...`。
- **为什么必须清零**：backward 对 grad 是 `+=` 累积（多路径汇入、batch 共享参数），
  不清零会混入上一步的旧梯度。

### 3.5 形状类

```java
public Tensor reshape(int... shape)
```
- **行为**：返回**视图**——新建 Tensor、新 shape，**共享同一个 `data` 数组**（元素总数必须相等，否则抛异常）。改一个另一个跟着变。
- **用途**：多头注意力的拆头/合头：
  ```
  Q [B,T,D] --reshape--> [B,T,H,Dh] --transpose(Ops)--> [B,H,T,Dh]   拆头
  [B,H,T,Dh] --transpose(Ops)--> [B,T,H,Dh] --reshape--> [B,T,D]     合头
  ```
- **为什么视图不复制**：拆头/合头每层每步发生，复制太浪费。
- **使用纪律**：只用于"换观察角度"，绝不当拷贝用。

### 3.6 调试类

```java
public String describe()
@Override public String toString()   // 直接调 describe()
```
- **行为**：返回 `shape + 前 8 个元素 + min/max/mean`。
- **用途**：每写完一层 forward 先打印看一眼——形状对不对、数值有没有异常放大。
  开发期使用频率最高的方法。

---

## 4. 张量的四种身份

| 身份 | data 是什么 | grad 谁关心 | 例子 |
|------|------------|-------------|------|
| ① 参数 | 可学习权重 | **AdamW 用它更新参数** | `wte`、`Linear.w`、`ln.γ` |
| ② 激活 | 前向中间结果 | backward 的"传输线"，用完即弃 | `x`、注意力得分、`logits` |
| ③ 梯度载体 | —（用 grad 字段） | 参数的 grad 沉积下来 | 每个 `param.grad` |
| ④ 常量缓冲 | 固定不动的表 | 无人 | 因果掩码 `[T,T]` |

> **读表技巧**：shape 含 B 的一定是激活（每步重算）；不含 B 的要么参数要么缓冲。

---

## 5. GPT 全张量清单（shape 一览）

参考配置 B=32, T=128, D=128, H=4, Dh=32, V=65：

| 张量 | shape | 身份 | 归属 |
|------|-------|------|------|
| `wte` | [V, D] = [65,128] | 参数 | 词嵌入 |
| `wpe` | [T, D] = [128,128] | 参数 | 位置嵌入 |
| `attn.qkv.w` | [D, 3D] = [128,384] | 参数 | 每层注意力 |
| `attn.qkv.b` | [3D] | 参数(bias) | 每层注意力 |
| `attn.proj.w` | [D, D] | 参数 | 每层注意力 |
| `ffn.w1` / `ffn.w2` | [D,4D] / [4D,D] | 参数 | 每层前馈 |
| `ln.γ` / `ln.β` | [D] ×2 | 参数 | 每个 LayerNorm |
| `lmHead.w` | [D, V] | 参数 | 输出层 |
| `x`（嵌入和） | [B,T,D] | 激活 | 主干 |
| `q,k,v` | [B,T,D]→[B,H,T,Dh] | 激活(视图) | 注意力 |
| `scores` | [B,H,T,T] | 激活 | 掩码前得分 |
| `attn` | [B,H,T,T] | 激活 | softmax 后权重 |
| `ffn 中间层` | [B,T,4D] | 激活 | 前馈 |
| `logits` | [B,T,V] | 激活 | 输出 |
| `loss` | [1] | 激活 | 训练目标 |
| 因果掩码 | [T,T] | 缓冲 | 模型持有 |

---

## 6. data / grad 读写权限总表

全项目**谁在什么时候写什么**，一表定生死：

| 操作 | 写 data | 写 grad | 发生时机 |
|------|---------|---------|---------|
| `randn` | ✅ 权重参数 | — | 初始化，一次 |
| `zeros`/构造器 | ✅ bias、mask | — | 初始化，一次 |
| `zeroGrad()` | ❌ | ✅ 清零 | 每步开头，一次 |
| backward 累加 | ❌ | ✅ `+=` | 每步，多次 |
| AdamW step | ✅ **训练期唯一写 data 处** | （只读） | 每步结尾，一次 |

---

## 7. 一个训练步的生命线（Linear 为例）

```
Trainer 每一步：
  ① for (param : 所有参数) param.zeroGrad()   ← grad 清零，data 不动
  ② forward：  y = x·w + b
       x, y 是激活 Tensor（本步用完丢弃）
       Linear 内部缓存 xCache = x              ← 供 backward 用
  ③ loss 算出（标量 Tensor，shape [1]）
  ④ backward：从 dLoss=1 往回走，Linear 收到 dY：
       w.grad[i] += (xᵀ·dY) 的对应元素        ← 梯度沉积进参数
       b.grad[i] += 按列求和(dY)
       返回 dX = dY·wᵀ                         ← 梯度继续向上游流
  ⑤ AdamW：param.data[i] -= lr × 依据 param.grad 的更新量   ← 参数进化
```

**一句话**：`data` 沿前向往右流，决定输出；`grad` 沿反向往左流，决定每个参数怎么改。

---

## 8. 自测清单（实现完成后逐条验证）

```java
// 1. 形状与索引
Tensor t = new Tensor(2, 3);
assert t.size() == 6;
t.set(5f, 1, 2);
assert t.get(1, 2) == 5f;          // flatIndex(1,2) == 5
assert t.flatIndex(1, 2) == 5;

// 2. 默认全零
assert t.get(0, 0) == 0f;          // 构造出来 data 自动全零

// 3. randn 统计特性
Tensor r = Tensor.randn(0.02f, 100000);
// 均值 ≈ 0（|mean| < 0.001），绝大多数值在 ±3×0.02 内
Tensor.seed(42); Tensor a = Tensor.randn(1f, 5);
Tensor.seed(42); Tensor b = Tensor.randn(1f, 5);
// a 与 b 逐元素相等（seed 可复现）

// 4. zeroGrad 语义
assert t.grad == null;             // 初始 null
t.zeroGrad();                      // 首次分配
t.grad[0] = 1f;
assert t.data[0] == 0f;            // ★ data 不受影响
t.zeroGrad();
assert t.grad[0] == 0f;            // ★ 旧梯度被清零

// 5. reshape 是视图
Tensor v = t.reshape(3, 2);
v.set(9f, 0, 0);
assert t.get(0, 0) == 9f;          // 共享同一 data
// reshape(7) 应抛异常（元素数不等）

// 6. describe 可读
System.out.println(t.describe());
```

---

## 9. 已知坑位备忘

| 坑 | 说明 |
|----|------|
| varargs 顺序 | `set(float v, int... idx)`——值在前，索引在后，Java 规定 varargs 必须最后 |
| varargs 性能 | `get`/`set` 每次调用分配 int 数组；matMul 等热点用 `flatIndex` + 直取 `data` |
| reshape 别名 | 视图共享 data，改一变二；只当"换角度"用，不当拷贝用 |
| grad 判空 | 只要遵守"每步开头 zeroGrad"的约定，backward 里不需要判 null |
| 标量 | 统一用 shape `[1]`，不搞 0 维 |
| 行主序换算 | 三维 `(b,t,d)` → `b*T*D + t*D + d`；写循环前先在纸上推一遍 |
