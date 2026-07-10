import torch
import torch.nn as nn

# 模型
model = nn.Linear(1, 1)

# 优化器
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 训练数据
x = torch.tensor([[3.0]])
target = torch.tensor([[6.0]])

# 训练 20 次
for i in range(20):

    # 1️⃣ 前向传播
    pred = model(x)

    # 2️⃣ 计算 loss
    loss = (pred - target) ** 2

    # 3️⃣ 反向传播
    loss.backward()

    # 4️⃣ 更新参数
    optimizer.step()

    # 5️⃣ 清空梯度
    optimizer.zero_grad()

    print(f"第{i+1}次训练: 预测={pred.item():.4f}, loss={loss.item():.4f}")