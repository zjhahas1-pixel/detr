import json
import os

def labelme_to_coco_merge(existing_coco_path, labelme_json_dir, output_coco_path):
    print("正在加载现有的 COCO 数据...")
    with open(existing_coco_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 1. 获取当前最大的 image_id 和 annotation_id
    max_img_id = max([img['id'] for img in coco_data.get('images', [])], default=0)
    max_ann_id = max([ann['id'] for ann in coco_data.get('annotations', [])], default=0)
    
    # 找到所有的 LabelMe json 文件
    json_files = [f for f in os.listdir(labelme_json_dir) if f.endswith('.json')]
    
    added_imgs = 0
    added_anns = 0
    
    print(f"发现 {len(json_files)} 个 LabelMe 标注文件，开始转换并合并...")
    
    for json_file in json_files:
        with open(os.path.join(labelme_json_dir, json_file), 'r', encoding='utf-8') as f:
            labelme_data = json.load(f)
            
        # 2. 从 LabelMe 中提取图像信息
        # 处理路径分隔符（把类似 "..\\00020168.jpg" 变成 "00020168.jpg"）
        raw_image_path = labelme_data.get('imagePath', '')
        file_name = os.path.basename(raw_image_path.replace('\\', '/'))
        
        height = labelme_data.get('imageHeight')
        width = labelme_data.get('imageWidth')
        
        # 将新图像加入 images 字典
        max_img_id += 1
        current_img_id = max_img_id
        coco_data['images'].append({
            "id": current_img_id,
            "file_name": file_name,
            "height": height,
            "width": width
        })
        added_imgs += 1
        
        # 3. 提取标注框 (shapes)
        for shape in labelme_data.get('shapes', []):
            # 只处理矩形框，并且你的类别是 mounting
            if shape['shape_type'] != 'rectangle':
                continue
                
            points = shape['points']
            if len(points) != 2:
                continue
                
            # LabelMe 的点是 [[x1, y1], [x2, y2]]
            x1, y1 = points[0]
            x2, y2 = points[1]
            
            # 计算 COCO 所需的 [x_min, y_min, width, height]
            x_min = min(x1, x2)
            y_min = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            area = w * h
            
            if area <= 0:
                continue
                
            max_ann_id += 1
            coco_data['annotations'].append({
                "id": max_ann_id,
                "image_id": current_img_id,
                "category_id": 1,  # 你的 mounting 类别 ID
                "segmentation": [],
                "area": area,
                "bbox": [x_min, y_min, w, h],
                "iscrowd": 0
            })
            added_anns += 1

    # 4. 保存最终的 COCO 文件
    print(f"正在保存合并后的数据到 {output_coco_path}...")
    with open(output_coco_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=4) 
        
    print(f"✅ 转换合并成功！共新增图片: {added_imgs} 张，新增标注框: {added_anns} 个。")

# ================= 使用示例 =================
if __name__ == '__main__':
    # 你现有的 COCO 文件路径
    EXISTING_COCO = 'dataset/dataV2/annotations/train.json'  
    # 你截图里存放 LabelMe json 文件的文件夹路径
    LABELME_JSON_DIR = '/root/data1/PaddleDetection/dataset/dataV2/annotations/1' 
    # 输出的新合并文件路径 (建议换个名字，免得覆盖原文件弄丢数据)
    OUTPUT_COCO = 'dataset/dataV2/annotations/merged_output.json'
    
    labelme_to_coco_merge(EXISTING_COCO, LABELME_JSON_DIR, OUTPUT_COCO)

