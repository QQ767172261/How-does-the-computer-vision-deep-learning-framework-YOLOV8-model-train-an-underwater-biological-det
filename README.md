计算机视觉深度学习框架YOLOV8模型如何训练水下生物检测数据集 通过训练的权重推理识别检测海底生物检测数据集中的海参海胆扇贝海星鱼类潜水员海龟等
@[toc]
以下文字及代码仅供参考学习使用。

计算机视觉深度学习框架YOLOV8模型如何训练水下生物检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28eefb9a9724470486f78705ad561170.png)

---
水下目标检测数据集10类别 YOLO格式 14,000张高清图片
### **水下目标检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 水下目标检测数据集 |
| **总图像数量** | 14,000 张高清图片 |
| **图像来源** | 多种真实海洋环境（如珊瑚礁、深海、近岸水域等） |
| **分辨率** | 高清（具体尺寸未提供，通常为1920×1080或类似） |
| **标注格式** | `.txt`（YOLO 格式，归一化坐标） |
| **适用框架** | YOLO 系列（YOLOv5/v8/v11等）、其他支持YOLO格式的目标检测模型 |
| **数据划分** | 训练集：9,800 张（70%）<br>验证集：4,200 张（30%） |
| **增强数据** | 包含未参与训练的**数据增强样本**（单独存放，可用于测试或迁移学习） |
| **应用场景** | 海洋生物研究、科研分析、深度学习模型训练与验证 |

---

### **类别标签对照表（共10类）**

| 类别编号 | 英文名称 | 中文名称 | 备注 |
|----------|----------|----------|------|
| 0 | holothurian | 海参 | 常见底栖生物 |
| 1 | echinus | 海胆 | 棘皮动物 |
| 2 | scallop | 扇贝 | 双壳类软体动物 |
| 3 | starfish | 海星 | 典型海洋生物 |
| 4 | fish | 鱼类 | 多种海洋鱼类 |
| 5 | corals | 珊瑚 | 珊瑚礁生态系统关键物种 |
| 6 | diver | 潜水员 | 人工目标，用于人机共存场景检测 |
| 7 | cuttlefish | 乌贼 | 头足类动物，形态多变 |
| 8 | turtle | 海龟 | 保护类海洋动物 |
| 9 | jellyfish | 水母 | 透明或半透明，检测难度较高 |

---

### **数据集划分统计**

| 数据集类型 | 图像数量 | 占比 | 用途 |
|------------|----------|------|------|
| 训练集 | 9,800 张 | 70% | 用于模型训练 |
| 验证集 | 4,200 张 | 30% | 用于模型调参与性能评估 |
| **总计** | **14,000 张** | **100%** | —— |

> ✅ **增强数据说明**：另附未参与训练的数据增强样本（如旋转、模糊、亮度变化等），可用于模型鲁棒性测试或迁移学习。

---


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/836bd36a753c414085f374366920ece2.png)
为了使用 **YOLOv8** 训练和推理一个包含 10 类海洋目标的水下高清图像数据集（共 14,000 张图片），我们将从环境搭建、数据准备、模型训练、推理到评估提供完整的技术流程与代码。

---

## ✅ 一、环境配置

### 1. 安装 CUDA 驱动（GPU 支持）

确保你的系统已安装 NVIDIA 显卡驱动和 CUDA Toolkit：

```bash
nvidia-smi
```

输出应显示 GPU 信息。推荐 CUDA 版本：11.8 或 12.1。

---

### 2. 安装 Anaconda

下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)（Python 3.9+ 推荐）。

---

### 3. 创建 Python 虚拟环境

```bash
conda create -n underwater_yolo python=3.9
conda activate underwater_yolo
```

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/43dd73abeb7d46728ce3de5f3006ef22.png)


### 4. 安装依赖项

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 YOLOv8 官方库
pip install ultralytics opencv-python numpy matplotlib tqdm scikit-learn

# 可选：TensorBoard 可视化
pip install tensorboard
```

验证安装：

```python
python -c "import torch; print(torch.cuda.is_available())"
# 应输出 True
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b482fc78fc8d49889762b06657c77964.png)

## ✅ 二、数据集结构与 `data.yaml` 配置

### 数据目录结构

```
underwater_dataset/
├── images/
│   ├── train/          # 9800 张
│   └── val/            # 4200 张
├── labels/
│   ├── train/          # 对应的 .txt 标注文件
│   └── val/            # 对应的 .txt 标注文件
└── data.yaml           # 数据集配置文件
```

### 创建 `data.yaml`

在项目根目录创建 `data.yaml` 文件：

```yaml
# data.yaml
train: ./underwater_dataset/images/train
val: ./underwater_dataset/images/val

# 类别数量
nc: 10

# 类别名称（英文）
names: 
  - holothurian
  - echinus
  - scallop
  - starfish
  - fish
  - corals
  - diver
  - cuttlefish
  - turtle
  - jellyfish

# 中文映射（仅用于可视化）
names_zh:
  - 海参
  - 海胆
  - 扇贝
  - 海星
  - 鱼类
  - 珊瑚
  - 潜水员
  - 乌贼
  - 海龟
  - 水母
```

---

## ✅ 三、调用官方预训练模型并开始训练

### 使用 YOLOv8 官方预训练模型（如 `yolov8x.pt`）

```python
from ultralytics import YOLO

# 加载预训练模型（可选：yolov8n, yolov8s, yolov8m, yolov8l, yolov8x）
model = YOLO('yolov8x.pt')  # 下载自动进行

# 开始训练
results = model.train(
    data='data.yaml',           # 数据配置文件
    epochs=150,                 # 训练轮数
    batch=16,                   # 批次大小（根据显存调整）
    imgsz=1280,                 # 输入图像尺寸（适合小目标检测）
    optimizer='AdamW',          # 优化器
    lr0=0.001,                  # 初始学习率
    augment=True,               # 启用内置数据增强
    hsv_h=0.015,                # 色彩扰动
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,               # 随机旋转
    translate=0.1,
    scale=0.5,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,
    project='runs/train',       # 保存路径
    name='underwater_yolov8x',  # 实验名称
    save=True,
    save_period=10,             # 每10轮保存一次
    cache=False                 # 若内存充足可设为 True 加速加载
)
```

> 💡 **提示**：
> - 若显存不足，降低 `batch` 或使用 `yolov8m.pt`
> - `imgsz=1280` 有助于提升小目标检测精度（水下目标常较小）

---

## ✅ 四、推理代码（单图/批量/视频）

### 1. 单张图像推理

```python
from ultralytics import YOLO
from PIL import Image

# 加载训练好的模型
model = YOLO('runs/train/underwater_yolov8x/weights/best.pt')

# 推理
results = model('test_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # BGR to RGB
    im.show()
```

---

### 2. 批量图像推理（文件夹）

```python
import os
from pathlib import Path

source_dir = 'path/to/test_images/'
output_dir = 'runs/detect/predictions'

os.makedirs(output_dir, exist_ok=True)

results = model(source_dir, save=True, project=output_dir, name='batch_predict')
print(f"批量推理完成，结果保存在 {output_dir}")
```

---

### 3. 视频检测

```python
results = model.predict(
    source='underwater_video.mp4',
    save=True,
    project='runs/detect/video',
    name='result',
    show=False
)
print("视频检测完成")
```

---

### 4. 摄像头实时检测（OpenCV）

```python
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow('YOLOv8 Real-time Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## ✅ 五、模型评估（验证集）

```python
# 在验证集上评估
metrics = model.val(
    data='data.yaml',
    split='val',
    batch=16,
    imgsz=1280,
    save_json=False,
    project='runs/val',
    name='underwater_eval'
)

# 输出关键指标
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")

# 每类 AP
for i, name in enumerate(model.names):
    print(f"{name}: AP@0.5 = {metrics.box.ap[i]:.4f}")
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/311e7e5a71df455595b8d49c09a5fb4b.png)

## ✅ 六、可视化与结果分析

### 1. 绘制中文标签（可选）

```python
# 修改模型类名显示为中文
model.names = ['海参', '海胆', '扇贝', '海星', '鱼类', '珊瑚', '潜水员', '乌贼', '海龟', '水母']

results = model('test.jpg')
results[0].plot()  # 此时显示中文标签
```

### 2. 使用 TensorBoard 查看训练曲线

```bash
tensorboard --logdir runs/train/underwater_yolov8x
```

---

## ✅ 七、导出模型（ONNX / TensorRT / CoreML）可根据电脑系统

```python
# 导出为 ONNX（通用部署格式）
model.export(format='onnx', dynamic=True, opset=13)

# 导出为 TensorRT（NVIDIA GPU 加速）
model.export(format='engine', half=True, dynamic=True)

# 导出为 TFLite（移动端）
model.export(format='tflite')
```

---

以上文字及代码仅供参考学习使用。
