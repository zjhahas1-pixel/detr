import os
import sys
import glob
import json
import shutil
from tqdm import tqdm

# 引入 PaddleDetection 路径
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

import paddle
from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config
from ppdet.utils.logger import setup_logger

logger = setup_logger('train')

# ================= 配置区域 =================
# 1. 你的输入图片文件夹
INPUT_FOLDER = "dataset/test/images1"  

# 2. 结果保存文件夹
OUTPUT_FOLDER = "dataset/test/res"

# 3. 置信度阈值 (大于0.5的框才保存)
THRESHOLD = 0.8

# 4. 你的配置文件 (已填好)
CONFIG_PATH = "configs/rtdetr/rtdetr.yml"

# 5. 你的权重文件 (已填好)
WEIGHTS_PATH = "output/best_model/model.pdparams"
# ===========================================

def get_images(folder):
    exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    images = []
    for ext in exts:
        images.extend(glob.glob(os.path.join(folder, ext)))
        images.extend(glob.glob(os.path.join(folder, ext.upper())))
    return sorted(images)

def main():
    # 1. 准备环境
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # 加载模型
    cfg = load_config(CONFIG_PATH)
    merge_config({})  # ✅ 正确写法，传入空字典
    if 'use_gpu' not in cfg: cfg.use_gpu = False
    
    # 强制使用 GPU (如果可用)
    if paddle.is_compiled_with_cuda():
        paddle.set_device('gpu')
    else:
        paddle.set_device('cpu')

    check_config(cfg)
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(WEIGHTS_PATH)

    # 2. 获取图片列表
    image_paths = get_images(INPUT_FOLDER)
    if len(image_paths) == 0:
        print(f"文件夹 {INPUT_FOLDER} 是空的！")
        return

    print(f"开始预测文件夹: {INPUT_FOLDER} (共 {len(image_paths)} 张)")
    
    # 3. 批量预测 (每次10张，防止内存溢出)
    BATCH_SIZE = 500
    saved_count = 0
    
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE)):
        batch_imgs = image_paths[i : i+BATCH_SIZE]
        
        # 预测并生成 bbox.json
        trainer.predict(
            images=batch_imgs,
            draw_threshold=THRESHOLD,
            output_dir=OUTPUT_FOLDER,
            save_results=True,
            visualize=True
        )

        # 读取结果并过滤
        json_path = os.path.join(OUTPUT_FOLDER, "bbox.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                res = json.load(f)
            
            # 找出有目标的图片ID
            valid_ids = set([x['image_id'] for x in res if x['score'] > THRESHOLD])
            
            # 清理废片
            for idx, img_path in enumerate(batch_imgs):
                fname = os.path.basename(img_path)
                out_path = os.path.join(OUTPUT_FOLDER, fname)
                
                if os.path.exists(out_path):
                    if idx in valid_ids:
                        saved_count += 1 # 保留
                    else:
                        os.remove(out_path) # 删除没目标的图
    
    # 清理最后残留的json
    final_json = os.path.join(OUTPUT_FOLDER, "bbox.json")
    if os.path.exists(final_json): os.remove(final_json)

    print(f"\n预测完成！只保留了 {saved_count} 张检测到目标的图片。")
    print(f"保存路径: {OUTPUT_FOLDER}")

if __name__ == '__main__':
    main()