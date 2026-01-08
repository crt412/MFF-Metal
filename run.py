import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
import model

# 1. 配置路径
model_path = ".\\model.pth"  # 预训练模型路径
data_folder = "Img"    # 源照片数据文件夹路径
output_folder = "output"   # 输出文件夹路径

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 2. 加载模型并设置为 CPU 模式
model = model.self_net()  # 实例化模型
checkpoint = torch.load(model_path, map_location=torch.device("cpu"))  # 加载检查点
# model.load_state_dict(checkpoint["state_dict"])  # 从检查点中提取并加载 state_dict
model.eval()  # 设置为评估模式

# 3. 定义图像预处理
transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor()
])

# 4. 遍历数据文件夹中的图片文件
image_files = [f for f in os.listdir(data_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
for idx, img_file in enumerate(image_files, start=1):
    # 5. 加载并预处理图像
    img_path = os.path.join(data_folder, img_file)
    image = Image.open(img_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)  # 添加批次维度 [1, 3, 200, 200]

    # 6. 预测
    with torch.no_grad():
        output = model(input_tensor)  # 得到预测结果
        output_np = output.squeeze().cpu().numpy()  # 转为 NumPy 数组

    # 检查输出的维度，并调整为 (200, 200) 格式
    if output_np.ndim > 2:
        output_np = output_np[0, :, :]  # 选取第一个通道

    # 7. 保存预测结果为 .npy 文件
    npy_filename = "c_prediction_"+os.path.splitext(img_file)[0] + ".npy"
    npy_path = os.path.join(output_folder, npy_filename)
    np.save(npy_path, output_np)

    # 8. 每处理 100 张图片后，显示最后一张的预测结果
    if idx % 100 == 0:
        plt.imshow(output_np, cmap='viridis')
        plt.title(f'Prediction for {img_file}')
        plt.colorbar()
        plt.savefig(f"{output_folder}/prediction_{idx}.png")
        plt.show()

    print(f"Processed {img_file} and saved prediction as {npy_filename}")

print("Processing completed!")
