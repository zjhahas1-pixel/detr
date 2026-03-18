import json
import os
import cv2

def add_negatives_to_coco(existing_coco_path, neg_img_dir, output_coco_path):
    print(f"正在读取现有的 COCO 文件: {existing_coco_path}")
    with open(existing_coco_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 获取当前最大的 image_id，接续往下排
    max_img_id = max([img['id'] for img in coco_data.get('images', [])], default=0)
    
    # 筛选常见图片格式
    valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')
    neg_files = [f for f in os.listdir(neg_img_dir) if f.endswith(valid_exts)]
    
    print(f"扫描到 {len(neg_files)} 张负样本图片，开始合并...")
    added_count = 0
    
    for img_file in neg_files:
        img_path = os.path.join(neg_img_dir, img_file)
        
        # 读取尺寸
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ 无法读取图片: {img_file}，可能已损坏，已跳过")
            continue
            
        height, width = img.shape[:2]
        
        # 仅追加到 images 字典，不生成任何标注
        max_img_id += 1
        coco_data['images'].append({
            "id": max_img_id,
            "file_name": img_file,
            "height": height,
            "width": width
        })
        added_count += 1

    # 保存
    print(f"正在保存到: {output_coco_path}")
    with open(output_coco_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=4)
        
    print(f"✅ 搞定！成功将 {added_count} 张负样本追加到了 COCO 格式中。")

# ================= 使用示例 =================
if __name__ == '__main__':
    # 你现有的 COCO 标注文件
    EXISTING_COCO = '/root/data1/PaddleDetection/dataset/dataV2/annotations/val.json'
    
    # 存放那批纯负样本的文件夹路径
    NEG_IMG_DIR = '/root/data1/PaddleDetection/dataset/test/fu_val'
    
    # 建议输出为一个新名字，防止覆盖原文件
    OUTPUT_COCO = '/root/data1/PaddleDetection/dataset/dataV2/annotations/val1.json'
    
    add_negatives_to_coco(EXISTING_COCO, NEG_IMG_DIR, OUTPUT_COCO)