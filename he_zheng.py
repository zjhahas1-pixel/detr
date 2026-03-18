import json
import os

def labelme_to_coco_and_merge(existing_coco_path, labelme_dir, output_coco_path):
    # 1. 加载你现有的基础 COCO 文件
    print(f"正在加载现有的 COCO 标注: {existing_coco_path}")
    with open(existing_coco_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    # 获取当前最大的 image_id 和 annotation_id，新数据从这里接续往下排
    max_img_id = max([img['id'] for img in coco_data.get('images', [])], default=0)
    max_ann_id = max([ann['id'] for ann in coco_data.get('annotations', [])], default=0)

    added_imgs = 0
    added_anns = 0

    # 2. 遍历包含新数据的 LabelMe 文件夹
    print(f"开始处理 {labelme_dir} 中的 LabelMe 标注文件...")
    for filename in os.listdir(labelme_dir):
        if not filename.endswith('.json'):
            continue

        labelme_json_path = os.path.join(labelme_dir, filename)
        with open(labelme_json_path, 'r', encoding='utf-8') as f:
            labelme_data = json.load(f)

        # 提取图片基本信息，统一路径格式提取纯文件名
        raw_image_path = labelme_data.get('imagePath', '')
        image_filename = os.path.basename(raw_image_path.replace('\\', '/'))
        height = labelme_data.get('imageHeight')
        width = labelme_data.get('imageWidth')

        # 将新图片信息注册到 COCO 的 images 字典中
        max_img_id += 1
        current_img_id = max_img_id
        coco_data['images'].append({
            "id": current_img_id,
            "file_name": image_filename,
            "height": height,
            "width": width
        })
        added_imgs += 1

        # 3. 提取标注框 (shapes)
        for shape in labelme_data.get('shapes', []):
            # 过滤非矩形框的数据
            if shape.get('shape_type') != 'rectangle':
                continue

            points = shape.get('points', [])
            if len(points) != 2:
                continue

            # LabelMe 格式为 [[x1, y1], [x2, y2]]
            x1, y1 = points[0]
            x2, y2 = points[1]

            # 转换为 COCO 所需的 [x_min, y_min, w, h] 格式
            x_min = min(x1, x2)
            y_min = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            area = w * h

            if area <= 0:
                continue

            # 为新标注框分配 ID，并加入 annotations 字典
            max_ann_id += 1
            coco_data['annotations'].append({
                "id": max_ann_id,
                "image_id": current_img_id,
                "category_id": 1,  # 爬跨行为类别 ID 为 1
                "segmentation": [],
                "area": area,
                "bbox": [x_min, y_min, w, h],
                "iscrowd": 0
            })
            added_anns += 1

    # 4. 保存合并后的完整 COCO 文件
    print(f"正在保存合并后的数据到: {output_coco_path}")
    with open(output_coco_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=4)

    print("\n✅ 转换并合并完成！")
    print(f"  - 成功新增图片: {added_imgs} 张")
    print(f"  - 成功新增标注框: {added_anns} 个")
    print(f"  - 整合后当前总图片数: {len(coco_data['images'])}")
    print(f"  - 整合后当前总标注数: {len(coco_data['annotations'])}")

# ================= 使用示例 =================
if __name__ == '__main__':
    # 替换为你实际的路径
    
    # 你现有的、需要被追加内容的基础 COCO JSON 文件
    EXISTING_COCO = '/root/data1/PaddleDetection/dataset/dataV2/annotations/train2.json'
    
    # 存放了这批新 LabelMe .json 文件的文件夹
    LABELME_DIR = '/root/data1/PaddleDetection/dataset/dataV2/annotion'
    
    # 最终生成的整合版 COCO 文件路径
    OUTPUT_COCO = '/root/data1/PaddleDetection/dataset/dataV2/annotations/train2.json'

    labelme_to_coco_and_merge(EXISTING_COCO, LABELME_DIR, OUTPUT_COCO)