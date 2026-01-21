---
title: McFly 架构与原理分析
date: 2026-01-21
tags:
  - rust
  - neural-network
  - cli-tools
  - shell-history
  - machine-learning
source: https://github.com/cantino/mcfly
---

# McFly 架构与原理分析

> McFly 是一个用 Rust 编写的智能 shell 历史搜索工具，使用小型神经网络对命令建议进行上下文感知排序。

## 核心亮点

- **极简神经网络**: 仅 3 个隐藏节点，权重硬编码到二进制
- **零配置启动**: 预训练权重嵌入，安装即用
- **SQL 内嵌推理**: SQLite 自定义函数实现排序
- **上下文感知**: 考虑目录、命令序列、成功率等 10 个特征

---

## 整体架构

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   CLI入口    │────▶│  History DB  │────▶│  Neural Net │
│  main.rs    │     │  (SQLite)    │     │  Ranking    │
└─────────────┘     └──────────────┘     └─────────────┘
       │                   │                    │
       ▼                   ▼                    ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Interface  │     │   Features   │     │   Trainer   │
│  (TUI)      │     │  Extraction  │     │  (学习)     │
└─────────────┘     └──────────────┘     └─────────────┘
```

### 运行模式

| 模式 | 功能 | 入口 |
|------|------|------|
| `Add` | 记录新命令到历史 | `src/main.rs:111-137` |
| `Search` | 搜索并排序命令 (Ctrl+R) | |
| `Train` | 训练神经网络 | |
| `Move` | 更新路径记录 | |
| `Init` | Shell 初始化 | |
| `Dump` | 导出历史 | |
| `Stats` | 统计信息 | |

### 核心模块

```
src/
├── main.rs                 # 入口，模式分发
├── cli.rs                  # 命令行解析 (clap)
├── settings.rs             # 配置管理
├── network.rs              # 神经网络前向传播
├── node.rs                 # 单个神经元
├── trainer.rs              # 训练循环
├── training_sample_generator.rs  # 训练数据生成
├── simplified_command.rs   # 命令模板化
├── interface.rs            # TUI 界面
└── history/
    ├── history.rs          # 数据库操作 & 特征计算
    ├── schema.rs           # 数据库 schema
    └── db_extensions.rs    # SQLite 自定义函数
```

---

## 神经网络设计

### 网络结构

```
输入层: 10 个特征 (归一化到 0-1)
         ↓
隐藏层: 3 个节点 (tanh 激活)
         ↓
输出层: 1 个节点 (tanh 激活) → 排名分数 [-1, 1]
```

> [!tip] 为什么只用 3 个隐藏节点？
> - 足够小，可以**硬编码预训练权重**到二进制
> - 无需任何 ML 库依赖 (不需要 PyTorch/TensorFlow)
> - 推理复杂度 O(1)，毫秒级响应
> - 权重可解释，便于调试

### 前向传播实现

```rust
// src/network.rs:92-100
pub fn compute(&mut self, features: &Features) {
    self.final_sum = self.final_bias;
    for i in 0..3 {
        // 每个隐藏节点计算点积
        self.hidden_node_sums[i] = self.hidden_nodes[i].dot(features);
        // tanh 激活
        self.hidden_node_outputs[i] = self.hidden_node_sums[i].tanh();
        // 累加到输出
        self.final_sum += self.hidden_node_outputs[i] * self.final_weights[i];
    }
    // 最终输出
    self.final_output = self.final_sum.tanh();
}
```

### 预训练权重

权重直接嵌入代码 (`src/network.rs:18-70`)：

```rust
pub fn default() -> Network {
    Network {
        final_bias: 0.021967408950498498,
        final_weights: [-0.48206487089688056, ...],
        hidden_nodes: [
            Node { offset: -0.878184962836099, weights: [...] },
            // ...
        ],
    }
}
```

> [!important] 设计决策
> 用户安装后立即可用，无需训练期。权重通过离线大规模训练获得。

---

## 排序特征 (10 维)

特征在 `src/history/history.rs:474-643` 通过 SQL 计算：

| 特征 | 含义 | 计算方式 |
|------|------|----------|
| `age_factor` | 命令年龄 | `(when_run_max - when_run) / history_duration` |
| `length_factor` | 命令长度 | `LENGTH(cmd) / max_length` |
| `exit_factor` | 历史成功率 | `SUM(success_count) / COUNT(*)` |
| `recent_failure_factor` | 最近失败 | `MAX(IF failed in 120s THEN 1 ELSE 0)` |
| `dir_factor` | 当前目录运行比例 | `SUM(IF run_in_dir) / COUNT(*)` |
| `selected_dir_factor` | 当前目录选中比例 | `SUM(IF selected_in_dir) / (total+1)` |
| `overlap_factor` | 上下文重叠度 | 与前 3 条命令的模板匹配度 |
| `immediate_overlap_factor` | 紧随上条命令比例 | `SUM(IF follows_last) / COUNT(*)` |
| `selected_occurrences_factor` | 被选中频率 | `SUM(selected) / max_selected` |
| `occurrences_factor` | 运行频率 | `COUNT(*) / max_occurrences` |

> [!note] 特征工程亮点
> 所有特征归一化到 `[0, 1]` 范围，让神经网络权重有意义且可解释。

### 上下文重叠计算

通过命令模板化实现 (`src/simplified_command.rs`)：

```
原始命令                      → 模板
─────────────────────────────────────────
"git commit -m 'fix bug'"   → "git commit -m QUOTED"
"cd /home/user/project"     → "cd PATH"
"ls -la /tmp"               → "ls -la PATH"
```

系统学习到命令序列模式，例如：
- `git push` 通常跟在 `git commit` 后面
- `make install` 通常跟在 `make` 后面

---

## SQL 内嵌神经网络

### 自定义 SQLite 函数

`src/history/db_extensions.rs:6-41`:

```rust
fn nn_rank(
    age_factor: f64,
    length_factor: f64,
    exit_factor: f64,
    recent_failure_factor: f64,
    dir_factor: f64,
    selected_dir_factor: f64,
    overlap_factor: f64,
    immediate_overlap_factor: f64,
    selected_occurrences_factor: f64,
    occurrences_factor: f64
) -> f64 {
    // 调用 Network::compute()
}
```

### 排序查询

```sql
SELECT cmd,
       nn_rank(age_factor, length_factor, ...) as rank
FROM contextual_commands
WHERE cmd GLOB '*search_term*'
ORDER BY rank DESC
LIMIT 10;
```

> [!tip] 巧妙设计
> 把神经网络推理放进 SQL 查询，一次查询完成筛选+排序，性能极高。

---

## 训练过程

### 超参数

```rust
// src/trainer.rs:20-23
const LEARNING_RATE: f64 = 0.000_005;  // 非常保守
const MOMENTUM: f64 = 0.0;              // 禁用动量
const BATCH_SIZE: usize = 1000;
const PLATEAU_THRESHOLD: usize = 3000;  // 无改进则停止
```

### 训练策略

```
1. 多次随机重启 (不同初始权重)
2. 每次重启:
   - 批量梯度下降
   - 监控损失变化
   - 3000 次无改进 → 停止
3. 保留所有重启中的最佳网络
```

### 训练数据生成

`src/training_sample_generator.rs`:

```rust
// 平衡采样策略 (lines 70-92)
if positive_count <= negative_count && is_selected {
    add_positive_example();
}
if negative_count <= positive_count && !is_selected {
    add_negative_example();
}
```

| 样本类型 | 来源 |
|----------|------|
| 正样本 | 用户实际选择的命令 |
| 负样本 | 匹配但未被选择的命令 |

> [!important] 为什么要平衡？
> 防止模型偏向高频命令，真实反映用户选择偏好。

---

## 模糊匹配后处理

神经网络排序后，再应用模糊匹配微调 (`src/history/history.rs:388-430`)：

```rust
// 计算模糊权重
fuzzy_weight = 1.0 - (match_start + match_length) / total_spans;

// 调整排名
new_rank = original_rank + fuzzy_factor * fuzzy_weight;
```

**两层排序策略**：
1. 神经网络：综合上下文排序
2. 模糊匹配：同分时优先短匹配/早匹配

---

## 数据库设计

### 主表: `commands`

```sql
CREATE TABLE commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cmd TEXT,              -- 完整命令
    cmd_tpl TEXT,          -- 简化模板
    session_id TEXT,       -- Shell 会话 ID
    when_run INTEGER,      -- Unix 时间戳
    exit_code INTEGER,     -- 退出码
    selected INTEGER,      -- 是否被用户选中
    dir TEXT,              -- 工作目录
    old_dir TEXT           -- 前一个目录
);
```

### 临时视图: `contextual_commands`

每次搜索时创建，包含所有 10 个特征和 `nn_rank()` 计算结果。

---

## 有趣的设计决策

### 1. 预训练权重硬编码

```
优点:
✓ 零配置，安装即用
✓ 无运行时 ML 依赖
✓ 二进制体积小

代价:
✗ 更新权重需要重新编译发布
```

### 2. 路径变更感知

`src/history/history.rs:203-248`:

```rust
// 检测 mv 命令，自动更新历史记录中的路径
fn possibly_update_paths(cmd: &str) {
    if cmd.starts_with("mv ") {
        // 解析源路径和目标路径
        // 更新 commands 表中的 dir 字段
    }
}
```

### 3. 会话隔离

- 每个 shell session 有独立 ID
- 支持按会话追踪命令上下文
- 避免不同终端窗口的命令序列混淆

### 4. 成功率追踪

- 记录每个命令的 `exit_code`
- 失败命令降权
- 最近 2 分钟内失败的命令额外降权

---

## 搜索流程 (Ctrl+R)

```mermaid
flowchart TD
    A[用户按 Ctrl+R] --> B[输入搜索词]
    B --> C[build_cache_table 创建特征视图]
    C --> D[SQL 查询 + nn_rank 计算分数]
    D --> E[按分数降序排列]
    E --> F[应用模糊匹配权重微调]
    F --> G[显示结果 + 高亮匹配]
    G --> H{用户选择}
    H -->|选中| I[记录到 selected_commands]
    H -->|取消| J[结束]
    I --> K[下次训练作为正样本]
```

---

## 关键文件速查

| 文件 | 职责 | 关键行号 |
|------|------|----------|
| `main.rs` | 入口，模式分发 | 111-137 |
| `network.rs` | NN 前向传播，预训练权重 | 92-100, 18-70 |
| `trainer.rs` | 训练循环，反向传播 | 19-289 |
| `history.rs` | 特征计算 SQL, find_matches | 474-643, 250-433 |
| `node.rs` | 单节点点积 | 41-58 |
| `training_sample_generator.rs` | 训练数据采样 | 14-124 |
| `interface.rs` | TUI 界面，键盘处理 | 107-1087 |
| `simplified_command.rs` | 命令模板生成 | 19-91 |
| `db_extensions.rs` | SQLite NN 函数 | 6-41 |
| `schema.rs` | 数据库 schema | 37-128 |

---

## 总结

McFly 的设计哲学是**极简但够用**：

| 方面 | 选择 | 理由 |
|------|------|------|
| 网络规模 | 3 隐藏节点 | 够用且可嵌入 |
| 权重来源 | 预训练硬编码 | 零配置 |
| 特征计算 | SQL 内完成 | 利用 SQLite 优化 |
| 训练数据 | 平衡采样 | 避免频率偏差 |
| 排序策略 | NN + 模糊 | 两层保证质量 |

> [!quote] 核心洞察
> 这是一个将机器学习嵌入命令行工具的优秀案例——复杂度适中、实用性强、用户体验好。证明了 ML 不一定需要大模型，小而精的网络在特定场景下同样有效。

---

## 相关链接

- [[Rust]]
- [[Neural Network]]
- [[SQLite]]
- [[Shell History]]
