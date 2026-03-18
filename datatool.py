

import os
import cv2
import glob
import numpy as np
import paddle
# 【修改点1】：移除了 create_reader，导入通用的 create 函数
from ppdet.core.workspace import load_config, merge_config, create
from ppdet.engine import Trainer

# ===================================================================
# 1. 请在这里填入你的配置信息
# ===================================================================
CONFIG_FILE = 'configs/semi_det/rtdetr_ssod/my_ssod.yml'   # 全监督配置文件
WEIGHT_FILE = 'results/base/output_full/best_model/model.pdparams' # 全监督最好权重

INPUT_DIR  = 'dataset/mydatas_10/train_unlabel_images/' # 【修改】存放所有无标签图片的文件夹路径
OUTPUT_DIR = 'visualize_results/'                # 【修改】可视化结果保存的文件夹路径

# 我们在 detr_ssod.py 中设置的解耦阈值
REG_THRESH = 0.6      # 回归阈值 (绿色框：分类回归都学)
FILTER_THRESH = 0.35  # 过滤阈值 (黄色框：只学分类，红色框：丢弃)
# ===================================================================

def main():
    print("正在加载模型和配置...")
    cfg = load_config(CONFIG_FILE)
    merge_config(cfg)
    
    # 确保输出文件夹存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有图片路径 (支持常见格式)
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = []
    for ext in valid_exts:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, f'*{ext}')))
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, f'*{ext.upper()}')))
    
    if len(image_paths) == 0:
        print(f"在 {INPUT_DIR} 中没有找到图片，请检查路径。")
        return
        
    print(f"共找到 {len(image_paths)} 张图片，准备开始批量推理...")
    
    # 初始化 Trainer 并加载全监督权重
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(WEIGHT_FILE)
    trainer.model.eval()
    
    # 遍历每一张图片进行推理
    with paddle.no_grad():
        for idx, img_path in enumerate(image_paths):
            img_name = os.path.basename(img_path)
            out_path = os.path.join(OUTPUT_DIR, img_name)
            
            # 【修改点2】：使用 create 动态实例化 Dataset 和 Reader，这种写法最稳定
            dataset = create('TestDataset')
            dataset.set_images([os.path.abspath(img_path)])
            
            # 这里的 0 表示 worker_num=0 (单线程读取，适合推理)
            loader = create('TestReader')(dataset, 0) 
            
            for data in loader:
                # 1. 模型前向传播
                preds = trainer.model(data)
                
                if 'bbox' in preds:
                    bboxes = preds['bbox'].numpy()
                else:
                    print(f"[{img_name}] 未能在输出中找到 bbox 键，跳过。")
                    continue

                # 2. 读取原图用于绘制
                img = cv2.imread(img_path)
                if img is None:
                    print(f"[{img_name}] 无法读取图片，跳过。")
                    continue

                # 3. 遍历预测结果并绘制
                for i in range(len(bboxes)):
                    class_id = int(bboxes[i, 0])
                    score = float(bboxes[i, 1])
                    
                    # 过滤极低分框，保持画面整洁
                    if score < 0.1:
                        continue
                        
                    xmin, ymin, xmax, ymax = map(int, bboxes[i, 2:6])
                        
                    # 核心逻辑：模拟回归解耦掩码逻辑
                    if score > REG_THRESH:
                        color = (0, 255, 0) # 绿色：置信度高，全监督学习
                        label = f"High: {score:.2f}"
                        thickness = 2
                    elif score > FILTER_THRESH:
                        color = (0, 255, 255) # 黄色：触发解耦，仅学习分类
                        label = f"Decoupled: {score:.2f}"
                        thickness = 2
                    else:
                        color = (0, 0, 255) # 红色：过滤丢弃
                        label = f"Filtered: {score:.2f}"
                        thickness = 1

                    # 绘制边界框与标签
                    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, thickness)
                    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(img, (xmin, ymin - 20), (xmin + text_width, ymin), color, -1)
                    cv2.putText(img, label, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                # 4. 保存图片
                cv2.imwrite(out_path, img)
                print(f"[{idx+1}/{len(image_paths)}] 完成预测并保存: {img_name}")
                
                break # 单张图片推理完成，跳出 loader 循环

    print(f"\n批量推理完成！所有可视化结果已保存至: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()