# 导入 PyTorch
import torch
from torch import nn
import torchmetrics
from torch.utils.data import DataLoader

# 导入 torchvision
import torchvision
from torchvision import datasets
from torchvision.transforms import ToTensor

# 导入 matplotlib 用于可视化
import matplotlib.pyplot as plt

from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"


# 设置训练数据
train_data = datasets.FashionMNIST(
    root="data",  # 数据下载到哪里
    train=True,  # 获取训练数据
    download=False,  # 如果数据不存在，是否下载数据
    transform=ToTensor(),  # 图像以 PIL 格式读取，将其转换为 Torch Tensor
    target_transform=None  # 对标签进行转换
)

# 设置测试数据
test_data = datasets.FashionMNIST(
    root="data",
    train=False,  # 获取测试数据
    download=False,
    transform=ToTensor()
)

# image, label = train_data[0]

# image.shape

class_names = train_data.classes


fig = plt.figure(figsize=(9, 9))
rows, cols = 4, 4

for i in range(1, rows * cols + 1):
    random_idx = torch.randint(0, len(train_data), size=[1]).item()
    img, label = train_data[random_idx]
    fig.add_subplot(rows, cols, i)
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(class_names[label])
    plt.axis(False)


# 设置批次大小超参数
BATCH_SIZE = 32

# 将数据集转换为可迭代对象（批次）
train_dataloader = DataLoader(
    train_data,  # 要转换为可迭代对象的数据集
    batch_size=BATCH_SIZE,  # 每个批次包含多少个样本
    shuffle=True  # 每个 epoch 是否打乱数据
)

test_dataloader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False  # 测试数据不打乱
)

# 检查创建的内容
print(f"Dataloaders: {train_dataloader, test_dataloader}")
print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")


train_features_batch, train_labels_batch = next(iter(train_dataloader))

# 创建一个展平层
flatten_model = nn.Flatten()  # 所有 nn 模块都可以作为一个模型（可以执行前向传播）

# 获取一个样本
x = train_features_batch[0]

# 展平这个样本
output = flatten_model(x)  # 执行前向传播


print(f"Shape before flattening: {x.shape} -> [颜色通道, 高度, 宽度]")
print(f"Shape after flattening: {output.shape} -> [颜色通道, 高度*宽度]")


class FashionMNISTModelV1(nn.Module):

    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()

        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # 将输入展平为一个向量
            nn.Linear(
                in_features=input_shape,
                out_features=hidden_units
            ),
            nn.ReLU(),
            nn.Linear(
                in_features=hidden_units,
                out_features=output_shape
            ),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)


model_1 = FashionMNISTModelV1(
    input_shape=784,  # 输入特征的数量
    hidden_units=10,
    output_shape=len(class_names)  # 需要的输出类别数量
).to(device)  

accuracy_fn = torchmetrics.Accuracy(
    task="multiclass",
    num_classes=len(train_data.classes)
).to(device)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    params=model_1.parameters(),
    lr=0.1
)




def train_step(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    accuracy_fn,
    device: torch.device = device
):
    train_loss, train_acc = 0, 0

    model.to(device)

    for batch, (X, y) in enumerate(data_loader):

        # 将数据发送到 GPU
        X, y = X.to(device), y.to(device)

        # 1. 前向传播
        y_pred = model(X)

        # 2. 计算损失
        loss = loss_fn(y_pred, y)

        train_loss += loss

        train_acc += accuracy_fn(
            y_pred.argmax(dim=1), y
        )*100  # 将 logits 转换为预测标签

        # 3. 优化器梯度清零
        optimizer.zero_grad()

        # 4. 反向传播计算梯度
        loss.backward()

        # 5. 更新参数
        optimizer.step()

    # 计算每个 epoch 的损失和准确率，并打印结果
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)

    print(
        f"Train loss: {train_loss:.5f} | "
        f"Train accuracy: {train_acc:.2f}%"
    )


def test_step(
    data_loader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    accuracy_fn,
    device: torch.device = device
):
    test_loss, test_acc = 0, 0

    model.to(device)

    # 将模型设置为评估模式
    model.eval()


    with torch.inference_mode():

        for X, y in data_loader:

            # 将数据发送到 GPU
            X, y = X.to(device), y.to(device)

            # 1. 前向传播
            test_pred = model(X)

            # 2. 计算损失和准确率
            test_loss += loss_fn(test_pred, y)

            test_acc += accuracy_fn(
                test_pred.argmax(dim=1), y  # 将预测结果转换为预测标签
            )*100

        # 调整指标并打印结果
        test_loss /= len(data_loader)
        test_acc /= len(data_loader)

        print(
            f"Test loss: {test_loss:.5f} | "
            f"Test accuracy: {test_acc:.2f}%\n"
        )




# 测量训练时间
from timeit import default_timer as timer


def print_train_time(
    start: float,
    end: float,
    device: torch.device = None
):


    total_time = end - start

    print(f"Train time on {device}: {total_time:.3f} seconds")

    return total_time



###开始训练
train_time_start_on_gpu = timer()

epochs = 3

for epoch in tqdm(range(epochs)):

    print(f"Epoch: {epoch}\n---------")

    train_step(
        data_loader=train_dataloader,
        model=model_1,
        loss_fn=loss_fn,
        optimizer=optimizer,
        accuracy_fn=accuracy_fn
    )

    test_step(
        data_loader=test_dataloader,
        model=model_1,
        loss_fn=loss_fn,
        accuracy_fn=accuracy_fn
    )


train_time_end_on_gpu = timer()

total_train_time_model_1 = print_train_time(
    start=train_time_start_on_gpu,
    end=train_time_end_on_gpu,
    device=device
)