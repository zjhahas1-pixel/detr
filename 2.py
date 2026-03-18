import json

def merge_coco_keep_negatives(json_path1, json_path2, output_path):
    print(f"正在读取基础文件: {json_path1}")
    with open(json_path1, 'r', encoding='utf-8') as f1:
        coco1 = json.load(f1)
        
    print(f"正在读取要合并的文件: {json_path2}")
    with open(json_path2, 'r', encoding='utf-8') as f2:
        coco2 = json.load(f2)

    # 1. 寻找基础文件中的最大 ID
    max_img_id = max([img['id'] for img in coco1.get('images', [])], default=0)
    max_ann_id = max([ann['id'] for ann in coco1.get('annotations', [])], default=0)

    # 用来记录第二个文件中 旧 image_id 到 新 image_id 的映射关系
    image_id_mapping = {}

    # 2. 合并 Images 并重映射 ID（不再过滤负样本）
    print("正在合并图片信息（包含负样本）...")
    added_imgs = 0
    
    for img in coco2.get('images', []):
        old_id = img['id']
        
        max_img_id += 1
        new_id = max_img_id
        
        image_id_mapping[old_id] = new_id  # 记录映射
        
        # 更新 ID 并加入基础文件
        img['id'] = new_id
        coco1['images'].append(img)
        added_imgs += 1

    # 3. 合并 Annotations 并重映射自身 ID 和绑定的 image_id
    print("正在合并标注信息...")
    added_anns = 0
    for ann in coco2.get('annotations', []):
        old_image_id = ann['image_id']
        
        # 检查该标注所属的图片 ID 是否在映射表中
        if old_image_id in image_id_mapping:
            ann['image_id'] = image_id_mapping[old_image_id]
        else:
            # 这种情况通常只发生在 JSON 本身就不规范时（标注指向了 images 列表里不存在的 ID）
            print(f"⚠️ 警告: 发现孤立标注 (指向不存在的图片 ID {old_image_id})，已跳过")
            continue
            
        # 更新标注框自身的 ID
        max_ann_id += 1
        ann['id'] = max_ann_id
        
        coco1['annotations'].append(ann)
        added_anns += 1

    # 4. 保存最终的合并文件
    print(f"正在保存合并后的数据到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f_out:
        json.dump(coco1, f_out, indent=4)
        
    print("\n✅ 合并大功告成！")
    print(f"  - 从第二个文件并入了 {added_imgs} 张图片（含正/负样本）。")
    print(f"  - 从第二个文件并入了 {added_anns} 个标注框。")
    print(f"  - 合并后的总图片数: {len(coco1['images'])}")
    print(f"  - 合并后的总标注数: {len(coco1['annotations'])}")

# ================= 使用示例 =================
if __name__ == '__main__':
    COCO_FILE_1 = '/root/data1/PaddleDetection/dataset/my_custom_dataset/mounting_train.json'
    COCO_FILE_2 = '/root/data1/PaddleDetection/dataset/dataV2/annotations/train_v1.json'
    OUTPUT_FILE = '/root/data1/PaddleDetection/dataset/dataV2/annotations/train.json'
    
    merge_coco_keep_negatives(COCO_FILE_1, COCO_FILE_2, OUTPUT_FILE)