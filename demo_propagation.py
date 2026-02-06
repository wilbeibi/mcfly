#!/usr/bin/env python3
"""
前向传播和反向传播完整演示
使用 McFly 的实际权重
"""

import math

class Color:
    """终端颜色"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'

def tanh(x):
    """tanh 激活函数"""
    return math.tanh(x)

def tanh_derivative(x):
    """tanh 的导数: 1 - tanh²(x)"""
    return 1 - math.tanh(x) ** 2

# McFly 的实际权重（简化版，只用4个特征）
nodes = [
    {
        "offset": -0.8782,
        "age": -0.9046,
        "dir": -0.2466,
        "exit": -0.3473,
        "overlap": 0.4792,
    },
    {
        "offset": -0.0436,
        "age": -0.2538,
        "dir": -2.2858,
        "exit": 0.2191,
        "overlap": -0.5623,
    },
    {
        "offset": -0.1199,
        "age": 0.3759,
        "dir": 0.3472,
        "exit": -0.1553,
        "overlap": 0.0937,
    }
]

final_bias = -0.3829
final_weights = [0.4466, -1.9550, -2.9633]

# 输入数据
features = {
    "age": 0.2,      # 比较新
    "dir": 1.0,      # 完全匹配当前目录
    "exit": 0.9,     # 成功率90%
    "overlap": 0.8,  # 与最近命令重叠80%
}

target = 1.0  # 用户实际选择了这个命令
lr = 0.000005  # 学习率

print("=" * 80)
print(f"{Color.BOLD}前向传播和反向传播完整演示{Color.END}")
print(f"{Color.CYAN}使用 McFly 的实际网络权重{Color.END}")
print("=" * 80)

# ============================================================================
# 第一部分：前向传播
# ============================================================================

print(f"\n{Color.HEADER}{'=' * 80}{Color.END}")
print(f"{Color.HEADER}第一部分：前向传播 (Forward Propagation){Color.END}")
print(f"{Color.HEADER}{'=' * 80}{Color.END}")

print(f"\n{Color.BOLD}输入特征：{Color.END}")
for key, value in features.items():
    print(f"  {key:8s} = {value:.1f}")
print(f"\n{Color.BOLD}真实标签：{Color.END} {target:.1f}")

# 隐层计算
hidden_sums = []
hidden_outputs = []

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 1: 隐层节点计算{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

for i, node in enumerate(nodes):
    print(f"\n{Color.CYAN}Node {i}:{Color.END}")

    # 计算加权和
    sum_val = node["offset"]
    print(f"  加权和 = offset + Σ(weight × feature)")
    print(f"         = {node['offset']:.4f} (offset)")

    for key in ["age", "dir", "exit", "overlap"]:
        contribution = node[key] * features[key]
        sum_val += contribution
        print(f"         + {node[key]:7.4f} × {features[key]:.1f} = {contribution:8.4f}  ({key})")

    print(f"         = {Color.GREEN}{sum_val:.4f}{Color.END}")
    hidden_sums.append(sum_val)

    # 应用激活函数
    output_val = tanh(sum_val)
    print(f"  激活输出 = tanh({sum_val:.4f}) = {Color.GREEN}{output_val:.4f}{Color.END}")
    hidden_outputs.append(output_val)

# 输出层计算
print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 2: 输出层计算{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

final_sum = final_bias
print(f"\n  最终加权和 = final_bias + Σ(final_weight × hidden_output)")
print(f"             = {final_bias:.4f} (bias)")

for i in range(3):
    contribution = final_weights[i] * hidden_outputs[i]
    final_sum += contribution
    print(f"             + {final_weights[i]:8.4f} × {hidden_outputs[i]:7.4f} = {contribution:8.4f}  (Node {i})")

print(f"             = {Color.GREEN}{final_sum:.4f}{Color.END}")

final_output = tanh(final_sum)
print(f"\n  最终输出 = tanh({final_sum:.4f}) = {Color.GREEN}{final_output:.4f}{Color.END}")

# 计算误差
error = 0.5 * (target - final_output) ** 2
print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 3: 计算误差{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

print(f"\n  误差 = 0.5 × (target - output)²")
print(f"       = 0.5 × ({target:.4f} - {final_output:.4f})²")
print(f"       = 0.5 × {(target - final_output):.4f}²")
print(f"       = {Color.RED}{error:.4f}{Color.END}")

print(f"\n  {Color.YELLOW}解读：网络预测 {final_output:.2f}，实际应该是 {target:.1f}")
print(f"        预测偏低，需要调整权重！{Color.END}")

# ============================================================================
# 第二部分：反向传播
# ============================================================================

print(f"\n{Color.HEADER}{'=' * 80}{Color.END}")
print(f"{Color.HEADER}第二部分：反向传播 (Backward Propagation){Color.END}")
print(f"{Color.HEADER}{'=' * 80}{Color.END}")

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 1: 输出层梯度{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

# ∂E/∂output
d_e_d_output = -(target - final_output)
print(f"\n  ∂E/∂output = -(target - output)")
print(f"             = -({target:.4f} - {final_output:.4f})")
print(f"             = {Color.GREEN}{d_e_d_output:.4f}{Color.END}")

# ∂output/∂final_sum
d_output_d_sum = tanh_derivative(final_sum)
print(f"\n  ∂output/∂final_sum = 1 - tanh²(final_sum)")
print(f"                     = 1 - tanh²({final_sum:.4f})")
print(f"                     = 1 - {tanh(final_sum):.4f}²")
print(f"                     = {Color.GREEN}{d_output_d_sum:.4f}{Color.END}")

# 输出层权重的梯度
print(f"\n  {Color.CYAN}输出层梯度计算：{Color.END}")

# final_bias
d_e_d_final_bias = d_e_d_output * d_output_d_sum * 1.0
print(f"\n    ∂E/∂final_bias = (∂E/∂output) × (∂output/∂sum) × 1.0")
print(f"                    = {d_e_d_output:.4f} × {d_output_d_sum:.4f} × 1.0")
print(f"                    = {Color.GREEN}{d_e_d_final_bias:.4f}{Color.END}")

output_gradients = []
for i in range(3):
    gradient = d_e_d_output * d_output_d_sum * hidden_outputs[i]
    output_gradients.append(gradient)
    print(f"\n    ∂E/∂final_weights[{i}] = (∂E/∂output) × (∂output/∂sum) × hidden_output[{i}]")
    print(f"                          = {d_e_d_output:.4f} × {d_output_d_sum:.4f} × {hidden_outputs[i]:.4f}")
    print(f"                          = {Color.GREEN}{gradient:.4f}{Color.END}")

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 2: 梯度传播到隐层{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

hidden_gradients = []

for i in range(3):
    # ∂final_sum/∂hidden_output[i]
    d_sum_d_hidden = final_weights[i]

    # ∂hidden_output[i]/∂hidden_sum[i]
    d_hidden_d_sum = tanh_derivative(hidden_sums[i])

    # 链式法则
    d_e_d_hidden_sum = d_e_d_output * d_output_d_sum * d_sum_d_hidden * d_hidden_d_sum
    hidden_gradients.append(d_e_d_hidden_sum)

    print(f"\n  {Color.CYAN}Node {i}:{Color.END}")
    print(f"    ∂final_sum/∂hidden_output[{i}] = final_weights[{i}] = {d_sum_d_hidden:.4f}")
    print(f"    ∂hidden_output[{i}]/∂hidden_sum[{i}] = 1 - tanh²({hidden_sums[i]:.4f}) = {d_hidden_d_sum:.4f}")
    print(f"\n    {Color.YELLOW}梯度传播（链式法则）：{Color.END}")
    print(f"    ∂E/∂hidden_sum[{i}] = (∂E/∂output) × (∂output/∂final_sum)")
    print(f"                        × (∂final_sum/∂hidden_output[{i}]) × (∂hidden_output[{i}]/∂hidden_sum[{i}])")
    print(f"                      = {d_e_d_output:.4f} × {d_output_d_sum:.4f} × {d_sum_d_hidden:.4f} × {d_hidden_d_sum:.4f}")
    print(f"                      = {Color.GREEN}{d_e_d_hidden_sum:.4f}{Color.END}")

    if i == 1 and abs(d_hidden_d_sum) < 0.1:
        print(f"\n    {Color.RED}⚠️  注意：Node 1 的 tanh 导数很小 ({d_hidden_d_sum:.4f})")
        print(f"        这是因为 hidden_sum[1] = {hidden_sums[i]:.4f} 很大（饱和区）")
        print(f"        导致梯度消失！{Color.END}")

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}Step 3: 隐层权重的梯度{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

node_gradients = []

for i in range(3):
    print(f"\n  {Color.CYAN}Node {i} 的权重梯度：{Color.END}")

    gradients = {}
    for key in ["age", "dir", "exit", "overlap"]:
        gradient = hidden_gradients[i] * features[key]
        gradients[key] = gradient
        print(f"    ∂E/∂node[{i}].{key:7s} = (∂E/∂hidden_sum[{i}]) × {key}_factor")
        print(f"                    {'':7s} = {hidden_gradients[i]:.4f} × {features[key]:.1f}")
        print(f"                    {'':7s} = {Color.GREEN}{gradient:.4f}{Color.END}")

    node_gradients.append(gradients)

# ============================================================================
# 第三部分：权重更新
# ============================================================================

print(f"\n{Color.HEADER}{'=' * 80}{Color.END}")
print(f"{Color.HEADER}第三部分：权重更新 (Weight Update){Color.END}")
print(f"{Color.HEADER}{'=' * 80}{Color.END}")

print(f"\n{Color.BOLD}学习率：{Color.END} {lr}")
print(f"\n{Color.YELLOW}更新公式：weight_new = weight_old - learning_rate × gradient{Color.END}")

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}输出层权重更新{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

# final_bias
increment = lr * d_e_d_final_bias
new_bias = final_bias - increment
print(f"\n  final_bias:")
print(f"    旧值 = {final_bias:.10f}")
print(f"    增量 = {lr} × {d_e_d_final_bias:.4f} = {increment:.10f}")
print(f"    新值 = {final_bias:.10f} - ({increment:.10f})")
print(f"         = {Color.GREEN}{new_bias:.10f}{Color.END}")
print(f"    变化 = {new_bias - final_bias:+.10f}")

for i in range(3):
    increment = lr * output_gradients[i]
    new_weight = final_weights[i] - increment
    print(f"\n  final_weights[{i}]:")
    print(f"    旧值 = {final_weights[i]:.10f}")
    print(f"    增量 = {lr} × {output_gradients[i]:.4f} = {increment:.10f}")
    print(f"    新值 = {final_weights[i]:.10f} - ({increment:.10f})")
    print(f"         = {Color.GREEN}{new_weight:.10f}{Color.END}")
    print(f"    变化 = {new_weight - final_weights[i]:+.10f}")

print(f"\n{Color.BLUE}{'─' * 80}{Color.END}")
print(f"{Color.BLUE}隐层权重更新（示例：Node 0）{Color.END}")
print(f"{Color.BLUE}{'─' * 80}{Color.END}")

for key in ["age", "dir", "exit", "overlap"]:
    old_weight = nodes[0][key]
    gradient = node_gradients[0][key]
    increment = lr * gradient
    new_weight = old_weight - increment

    print(f"\n  node[0].{key}:")
    print(f"    旧值 = {old_weight:.10f}")
    print(f"    增量 = {lr} × {gradient:.4f} = {increment:.10f}")
    print(f"    新值 = {old_weight:.10f} - ({increment:.10f})")
    print(f"         = {Color.GREEN}{new_weight:.10f}{Color.END}")
    print(f"    变化 = {new_weight - old_weight:+.10f}")

# ============================================================================
# 总结
# ============================================================================

print(f"\n{Color.HEADER}{'=' * 80}{Color.END}")
print(f"{Color.HEADER}总结{Color.END}")
print(f"{Color.HEADER}{'=' * 80}{Color.END}")

print(f"""
{Color.BOLD}前向传播：{Color.END}
  输入 → 隐层（加权和 → tanh） → 输出层（加权和 → tanh） → 预测
  保存所有中间值：hidden_sums, hidden_outputs, final_sum

{Color.BOLD}反向传播：{Color.END}
  误差 → 输出层梯度 → 隐层梯度（通过权重传播） → 输入层权重梯度
  使用链式法则：∂E/∂w = (∂E/∂output) × (∂output/∂sum) × (∂sum/∂w)

{Color.BOLD}权重更新：{Color.END}
  w_new = w_old - learning_rate × gradient
  学习率很小（{lr}），所以每次更新幅度很小

{Color.BOLD}关键观察：{Color.END}
  1. 预测 {final_output:.2f} < 真实 {target:.1f} → 权重需要调整让输出增大
  2. 梯度为负的权重会增加，梯度为正的权重会减少
  3. Node 1 的梯度很小（{hidden_gradients[1]:.4f}）→ 梯度消失
  4. 需要大量迭代才能收敛（因为学习率小）

{Color.BOLD}下一步：{Color.END}
  - 这只是 1 个样本的 1 次迭代
  - 实际训练需要 1000+ 个样本，数千次迭代
  - 误差会逐渐减小，预测会越来越准确
""")

print("=" * 80)
