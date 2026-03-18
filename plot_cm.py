import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def plot_confusion_matrix(gt_path, dt_path, save_path='confusion_matrix.png', score_thr=0.5):
    """
    绘制混淆矩阵
    :param gt_path: 验证集真值 JSON 路径
    :param dt_path: 模型预测结果 JSON 路径 (bbox.json)
    :param save_path: 图片保存路径
    :param score_thr: 置信度阈值 (只统计得分高于此值的框)
    """
    # 1. 加载数据
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(dt_path)
    
    # 获取类别ID和名称
    cat_ids = sorted(coco_gt.getCatIds())
    cats = coco_gt.loadCats(cat_ids)
    cat_names = [c['name'] for c in cats]
    
    # 矩阵初始化 (Num_Classes + 1) x (Num_Classes + 1)
    # 最后一项用于存放 Background (FP/FN)
    num_classes = len(cat_names)
    matrix = np.zeros((num_classes + 1, num_classes + 1))
    
    # 2. 遍历每张图片进行评估
    img_ids = sorted(coco_gt.getImgIds())
    
    print(f"正在计算混淆矩阵 (Score Threshold: {score_thr})...")
    
    for img_id in img_ids:
        # 获取该图的 GT 和 DT
        ann_ids = coco_gt.getAnnIds(imgIds=img_id)
        gt_anns = coco_gt.loadAnns(ann_ids)
        
        dt_ann_ids = coco_dt.getAnnIds(imgIds=img_id)
        dt_anns = coco_dt.loadAnns(dt_ann_ids)
        
        gt_matched = set() # 记录已被匹配的 GT 索引
        
        # 按照分数降序排列 DT (如果有的话)
        dt_anns = sorted(dt_anns, key=lambda x: x.get('score', 0), reverse=True)
        
        for dt in dt_anns:
            # 过滤低置信度预测
            if dt.get('score', 0) < score_thr: 
                continue
                
            dt_bbox = dt['bbox']
            dt_cat_id = dt['category_id']
            dt_cat_idx = cat_ids.index(dt_cat_id)
            
            best_iou = 0
            best_gt_idx = -1
            
            # 寻找该预测框匹配度最高的 GT
            for i, gt in enumerate(gt_anns):
                if i in gt_matched: continue 
                
                iou = compute_iou(dt_bbox, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i
            
            # 判定逻辑
            if best_iou > 0.5: # IoU 阈值通常固定为 0.5
                gt_cat_idx = cat_ids.index(gt_anns[best_gt_idx]['category_id'])
                matrix[gt_cat_idx, dt_cat_idx] += 1
                gt_matched.add(best_gt_idx)
            else:
                # 误检：预测有物体，但真值是背景
                matrix[num_classes, dt_cat_idx] += 1
        
        # 统计漏检 (FN): 真实有物体，但模型没框出来
        for i, gt in enumerate(gt_anns):
            if i not in gt_matched:
                gt_cat_idx = cat_ids.index(gt['category_id'])
                matrix[gt_cat_idx, num_classes] += 1

    # 3. 绘图
    labels = cat_names + ['Background']
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt='.0f', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title(f'Confusion Matrix (Score Thr={score_thr})')
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"混淆矩阵已成功保存至: {save_path}")

def compute_iou(box1, box2):
    # box format: [x, y, w, h]
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / (union_area + 1e-6)

if __name__ == '__main__':
    # ================= 配置区域 =================
    # 修改为你实际的文件路径
    GT_JSON = 'dataset/mydatas_10/annotations/val.json' 
    DT_JSON = 'bbox.json' 
    
    # 执行绘图
    plot_confusion_matrix(GT_JSON, DT_JSON, score_thr=0.5)
    # ===========================================