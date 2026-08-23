import torch

from torch import nn

from torchmetrics import Accuracy

from pathlib import Path

from helper_functions import plot_decision_boundary

from sklearn.model_selection import train_test_split

from sklearn.datasets import make_blobs

import matplotlib.pyplot as plt





device = "cuda" if torch.cuda.is_available() else "cpu"



# 设置创建数据的超参数

NUM_CLASSES = 3

NUM_FEATURES = 2



# 1. 创建多分类数据

X_blob, y_blob = make_blobs(n_samples=1000,

    n_features=NUM_FEATURES, # X 的特征

    centers=NUM_CLASSES, # y 的标签

    cluster_std=1.5 # 给聚类添加一点扰动

)

# 2. 将数据转换为张量

X_blob = torch.from_numpy(X_blob).type(torch.float)

y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

print(X_blob[:5], y_blob[:5])

# 3. 将数据划分为训练集和测试集

X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,

    y_blob,

    test_size=0.2

)

# 4. 绘制数据

plt.figure(figsize=(10, 7))

plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu)





# 构建模型

class BlobModel(nn.Module):

    def __init__(self, input_features, output_features, hidden_units=8):

        """初始化多分类模型所需的所有超参数。

        参数：

            input_features (int)：模型的输入特征数量。

            out_features (int)：模型的输出特征数量

              （也就是类别数量）。

            hidden_units (int)：层之间的隐藏单元数量，默认为 8。

        """

        super().__init__()

        self.linear_layer_stack = nn.Sequential(

            nn.Linear(in_features=input_features, out_features=hidden_units),

            # nn.ReLU(),

            nn.Linear(in_features=hidden_units, out_features=hidden_units),

            # nn.ReLU(),

            nn.Linear(in_features=hidden_units, out_features=output_features), # 有多少个类别？

        )

    def forward(self, x):

        return self.linear_layer_stack(x)


# 创建 BlobModel 的实例并将其发送到目标设备

model_0 = BlobModel(input_features=NUM_FEATURES,

                    output_features=NUM_CLASSES,

                    hidden_units=8).to(device)


# 创建损失函数和优化器

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(model_0.parameters(),

                            lr=0.1) # 练习：尝试修改这里的学习率，观察模型性能发生了什么变化

accuracy_fn=Accuracy(task="multiclass",num_classes=NUM_CLASSES).to(device)


# 训练模型



# 设置训练轮数

epochs = 1000


# 将数据放到目标设备

X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)

X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)


test_acc=0

for epoch in range(epochs):

    if test_acc<95:

        ### 训练阶段

        model_0.train()

        # 1. 前向传播

        y_logits = model_0(X_blob_train) # 模型输出原始 logits

        y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1) # 将 logits -> 预测概率 -> 预测标签

        # print(y_logits)

        # 2. 计算损失和准确率

        loss = loss_fn(y_logits, y_blob_train)

        acc = accuracy_fn(

                        y_pred,y_blob_train)*100

        # 3. 将优化器中的梯度清零

        optimizer.zero_grad()

        # 4. 损失反向传播

        loss.backward()

        # 5. 更新优化器

        optimizer.step()


        ### 测试阶段

        model_0.eval()

        with torch.inference_mode():

        # 1. 前向传播

            test_logits = model_0(X_blob_test)

            test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

            # 2. 计算测试损失和准确率

            test_loss = loss_fn(test_logits, y_blob_test)

            test_acc = accuracy_fn(test_pred,y_blob_test)*100

        # 打印训练过程中发生的情况

        if epoch % 100 == 0:

            print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test Loss: {test_loss:.5f}, Test Acc: {test_acc:.2f}%")

    else:

        print(f"测试准确率达到 {test_acc:.2f}%，停止训练。")

        break


plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)

plt.title("Train")

plot_decision_boundary(model_0, X_blob_train, y_blob_train)

plt.subplot(1, 2, 2)

plt.title("Test")

plot_decision_boundary(model_0, X_blob_test, y_blob_test)

plt.show()