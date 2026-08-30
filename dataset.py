import torch
from torch.utils.data import DataLoader,Dataset
from torchvision import datasets, transforms
from torch import nn
from typing import Tuple, Dict, List
import os
from PIL import Image
from pathlib import Path
from timeit import default_timer as timer 
from tqdm.auto import tqdm


device="cuda" if torch.cuda.is_available else "cpu"

def find_classes(directory: str) -> Tuple[List[str], Dict[str, int]]: 
    """查找目标目录中的类别文件夹名称。

    假设目标目录采用标准的图像分类数据集格式。

    参数:
        directory (str): 用于获取类别名称的目标目录。

    返回:
        Tuple[List[str], Dict[str, int]]:
        (类别名称列表, 类别名称到索引的字典)

    示例:
        find_classes("food_images/train")
        >>> (["class_1", "class_2"], {"class_1": 0, ...})
    """

    # 1. 扫描目标目录，获取类别名称
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())

    # 2. 如果没有找到类别名称，则抛出错误
    if not classes:
        raise FileNotFoundError(f"在 {directory} 中找不到任何类别。")

    # 3. 创建类别名称到索引的映射
    #    计算机更适合使用数字标签，而不是字符串标签
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    return classes, class_to_idx



# 1. 继承 torch.utils.data.Dataset
class ImageFolderCustom(Dataset):

    # 2. 初始化目标目录和变换（可选）参数
    def __init__(self, targ_dir: str, transform=None) -> None:

        # 3. 创建类属性

        # 获取所有图像路径
        # 注意：如果图像是 .png 或 .jpeg，需要修改这里的文件扩展名
        self.paths = list(Path(targ_dir).glob("*/*.jpg"))

        # 设置图像变换
        self.transform = transform

        # 创建 classes 和 class_to_idx 属性
        self.classes, self.class_to_idx = find_classes(targ_dir)

    # 4. 创建函数，用于加载图像
    def load_image(self, index: int) -> Image.Image:
        "通过图像路径打开图像并返回。"
        image_path = self.paths[index]
        return Image.open(image_path)

    # 5. 重写 __len__() 方法
    # 对于继承 torch.utils.data.Dataset 的子类，这是可选的，但推荐实现
    def __len__(self) -> int:
        "返回数据集中的样本总数。"
        return len(self.paths)

    # 6. 重写 __getitem__() 方法
    # 对于继承 torch.utils.data.Dataset 的子类，这是必须实现的
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        "返回一个数据样本，包括数据和标签（X, y）。"

        img = self.load_image(index)

        # 获取类别名称
        # 假设路径格式为 data_folder/class_name/image.jpeg
        class_name = self.paths[index].parent.name

        # 根据类别名称获取对应的数字索引
        class_idx = self.class_to_idx[class_name]

        # 如果设置了图像变换，则进行变换
        if self.transform:
            return self.transform(img), class_idx  # 返回数据和标签（X, y）
        else:
            return img, class_idx  # 返回数据和标签（X, y）



class TinyVGG(nn.Module):
    """
    Model architecture copying TinyVGG from: 
    https://poloclub.github.io/cnn-explainer/
    """
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, 
                      out_channels=hidden_units, 
                      kernel_size=3, # how big is the square that's going over the image?
                      stride=1, # default
                      padding=1), # options = "valid" (no padding) or "same" (output has same shape as input) or int for specific number 
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, 
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2) # default stride value is same as kernel_size
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # Where did this in_features shape come from? 
            # It's because each layer of our network compresses and changes the shape of our input data.
            nn.LazyLinear(
                      out_features=output_shape)
        )
    
    def forward(self, x: torch.Tensor):
        # x = self.conv_block_1(x)
        # # print(x.shape)
        # x = self.conv_block_2(x)
        # # print(x.shape)
        # x = self.classifier(x)
        # # print(x.shape)
        # return x
        return self.classifier(self.conv_block_2(self.conv_block_1(x))) # <- leverage the benefits of operator fusion




def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer):
    # Put model in train mode
    model.train()
    
    # Setup train loss and train accuracy values
    train_loss, train_acc = 0, 0
    
    # Loop through data loader data batches
    for batch, (X, y) in enumerate(dataloader):
        # Send data to target device
        X, y = X.to(device), y.to(device)

        # 1. Forward pass
        y_pred = model(X)

        # 2. Calculate  and accumulate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 

        # 3. Optimizer zero grad
        optimizer.zero_grad()

        # 4. Loss backward
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Calculate and accumulate accuracy metrics across all batches
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

    # Adjust metrics to get average loss and accuracy per batch 
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc




def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module):
    # Put model in eval mode
    model.eval() 
    
    # Setup test loss and test accuracy values
    test_loss, test_acc = 0, 0
    
    # Turn on inference context manager
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            # Send data to target device
            X, y = X.to(device), y.to(device)
    
            # 1. Forward pass
            test_pred_logits = model(X)

            # 2. Calculate and accumulate loss
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()
            
            # Calculate and accumulate accuracy
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))
            
    # Adjust metrics to get average loss and accuracy per batch 
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc


# 1. Take in various parameters required for training and test steps
def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
          epochs: int = 5):
    
    # 2. Create empty results dictionary
    results = {"train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }
    
    # 3. Loop through training and testing steps for a number of epochs
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer)
        test_loss, test_acc = test_step(model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn)
        
        # 4. Print out what's happening
        print(
            f"Epoch: {epoch+1} | "
            f"train_loss: {train_loss:.4f} | "
            f"train_acc: {train_acc:.4f} | "
            f"test_loss: {test_loss:.4f} | "
            f"test_acc: {test_acc:.4f}"
        )

        # 5. Update results dictionary
        # Ensure all data is moved to CPU and converted to float for storage
        results["train_loss"].append(train_loss.item() if isinstance(train_loss, torch.Tensor) else train_loss)
        results["train_acc"].append(train_acc.item() if isinstance(train_acc, torch.Tensor) else train_acc)
        results["test_loss"].append(test_loss.item() if isinstance(test_loss, torch.Tensor) else test_loss)
        results["test_acc"].append(test_acc.item() if isinstance(test_acc, torch.Tensor) else test_acc)

    # 6. Return the filled results at the end of the epochs
    return results






if __name__ == "__main__":

    
    image_path=Path("data/pizza_steak_sushi")
    train_dir = image_path / "train"
    test_dir = image_path / "test"

    data_transform = transforms.Compose([
        # Resize the images to 64x64
        transforms.Resize(size=(64, 64)),
        # Flip the images randomly on the horizontal
        transforms.RandomHorizontalFlip(p=0.5), # p = probability of flip, 0.5 = 50% chance
        # Turn the image into a torch.Tensor
        transforms.ToTensor() # this also converts all pixel values from 0 to 255 to be between 0.0 and 1.0 
    ])

    train_data_custom = ImageFolderCustom(targ_dir=train_dir, 
                                      transform=data_transform)
    test_data_custom = ImageFolderCustom(targ_dir=test_dir, 
                                     transform=data_transform)
    
    train_data = datasets.ImageFolder(root=train_dir, # target folder of images
                                    transform=data_transform, # transforms to perform on data (images)
                                    target_transform=None) # transforms to perform on labels (if necessary)

    test_data = datasets.ImageFolder(root=test_dir, 
                                    transform=data_transform)

    train_dataloader = DataLoader(dataset=train_data, #train_data_custom
                                batch_size=1, # how many samples per batch?
                                num_workers=1, # how many subprocesses to use for data loading? (higher = more)
                                shuffle=True) # shuffle the data?

    test_dataloader = DataLoader(dataset=test_data, #test_data_custom
                                batch_size=1, 
                                num_workers=1, 
                                shuffle=False) # don't usually need to shuffle testing data
    # Set number of epochs
    NUM_EPOCHS = 5

    # Recreate an instance of TinyVGG
    model_0 = TinyVGG(input_shape=3, # number of color channels (3 for RGB) 
                    hidden_units=10, 
                    output_shape=len(train_data.classes)).to(device)

    # Setup loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model_0.parameters(), lr=0.001)

    # Start the timer

    start_time = timer()

    # Train model_0 
    model_0_results = train(model=model_0, 
                            train_dataloader=train_dataloader,
                            test_dataloader=test_dataloader,
                            optimizer=optimizer,
                            loss_fn=loss_fn, 
                            epochs=NUM_EPOCHS)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")
