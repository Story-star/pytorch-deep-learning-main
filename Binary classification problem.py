from sklearn.datasets import make_circles

import torch

from torch import nn

from torchmetrics import Accuracy

from pathlib import Path

from helper_functions import plot_decision_boundary

from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt


device = "cuda" if torch.cuda.is_available() else "cpu"


# 创建 1000 个样本
n_samples = 1000

# 创建圆形数据
X, y = make_circles(
    n_samples,
    noise=0.03,  # 给数据点添加少量噪声
    random_state=42  # 固定随机状态，使每次生成相同的数据
)



plt.scatter(
    x=X[:, 0],
    y=X[:, 1],
    c=y,
    cmap=plt.cm.RdYlBu
)
# plt.show()


# 查看第一个样本的特征和标签
X_sample = X[0]
y_sample = y[0]

print(f"Values for one sample of X: {X_sample} and the same for y: {y_sample}")
print(f"Shapes for one sample of X: {X_sample.shape} and the same for y: {y_sample.shape}")


X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,  # 20% 用于测试，80% 用于训练
)


# 1. 创建一个继承自 nn.Module 的模型类
class CircleModelV0(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)

        self.relu = nn.ReLU()  # 添加 ReLU 激活函数


    def forward(self, x):

        # 在各个网络层之间使用 ReLU 激活函数
        return self.layer_3(
            self.relu(
                self.layer_2(
                    self.relu(
                        self.layer_1(x)
                    )
                )
            )
        )


# 4. 创建模型实例，并将模型发送到device
model_0 = CircleModelV0().to(device)


loss_fn = nn.BCEWithLogitsLoss()

# 创建优化器
optimizer = torch.optim.SGD(
    params=model_0.parameters(),
    lr=0.1
)

accuracy_fn = Accuracy("binary").to(device)


# 将数据发送到目标设备
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)


# 1. 创建模型保存目录
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)


# 2. 创建模型保存路径
MODEL_NAME = "Binary classification problem.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME


# 构建训练和评估循环
if Path(MODEL_SAVE_PATH).is_file():

    model_0.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model_0.to(device)

else:

    # 设置训练轮数
    epochs = 1500

    for epoch in range(epochs):

        ### 训练阶段
        model_0.train()

        # 1. 前向传播：模型输出原始 logits
        y_logits = model_0(X_train).squeeze()
        # 去掉多余的维度 1
        # 只有模型和数据位于同一个设备时，这样才能正常工作

        y_pred = torch.round(torch.sigmoid(y_logits))
        # 将 logits 转换为预测概率，再转换为预测标签

        loss = loss_fn(
            y_logits,  # BCEWithLogitsLoss 可以直接使用原始 logits
            y_train
        )

        acc = accuracy_fn(
            y_pred,
            y_train
        ) * 100

        # 3. 将梯度清零
        optimizer.zero_grad()

        # 4. 对损失进行反向传播
        loss.backward()

        # 5. 更新模型参数
        optimizer.step()


        ### 测试阶段
        model_0.eval()

        with torch.inference_mode():

            # 1. 前向传播
            test_logits = model_0(X_test).squeeze()

            test_pred = torch.round(torch.sigmoid(test_logits))

            # 2. 计算测试损失和测试准确率
            test_loss = loss_fn(
                test_logits,
                y_test
            )

            test_acc = accuracy_fn(
                test_pred,
                y_test
            ) * 100


        # 每训练 100 个 epoch 打印一次训练和测试结果
        if epoch % 100 == 0:

            print(
                f"Epoch: {epoch} | "
                f"Loss: {loss:.5f}, Accuracy: {acc:.2f}% | "
                f"Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%"
            )


    # 3. 保存模型的 state_dict
    print(f"Saving model to: {MODEL_SAVE_PATH}")

    torch.save(
        obj=model_0.state_dict(),
        # 只保存 state_dict()，也就是模型学习到的参数
        f=MODEL_SAVE_PATH
    )


# 可视化
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_0, X_train, y_train)

plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_0, X_test, y_test)

plt.show()