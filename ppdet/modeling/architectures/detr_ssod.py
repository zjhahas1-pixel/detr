# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved. 
#   
# Licensed under the Apache License, Version 2.0 (the "License");   
# you may not use this file except in compliance with the License.  
# You may obtain a copy of the License at   
#   
#     http://www.apache.org/licenses/LICENSE-2.0    
# 
# Unless required by applicable law or agreed to in writing, software   
# distributed under the License is distributed on an "AS IS" BASIS, 
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.  
# See the License for the specific language governing permissions and   
# limitations under the License.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from ppdet.core.workspace import register, create, merge_config
import paddle
import os
import cv2
import numpy as np
import paddle
import paddle.nn.functional as F
from ppdet.core.workspace import register, create
from ppdet.utils.logger import setup_logger
from ppdet.modeling.ssod.utils import filter_invalid
from .multi_stream_detector import MultiSteamDetector
logger = setup_logger(__name__)

__all__ = ['DETR_SSOD']
__shared__ = ['num_classes']


@register
class DETR_SSOD(MultiSteamDetector):
    def __init__(self,
                 teacher,
                 student,
                 train_cfg=None,
                 test_cfg=None,
                 teacher_cfg=None,
                 student_cfg=None,
                 RTDETRTransformer=None,
                 num_classes=80):
        super(DETR_SSOD, self).__init__(
            dict(
                teacher=teacher, student=student),
            train_cfg=train_cfg,
            test_cfg=test_cfg, )
        self.ema_start_iters = train_cfg['ema_start_iters']
        self.momentum = 0.9996
        self.cls_thr = None
        self.cls_thr_ig = None
        self.num_classes = num_classes
        if train_cfg is not None:
            self.freeze("teacher")
            self.unsup_weight = self.train_cfg['unsup_weight']
            self.sup_weight = self.train_cfg['sup_weight']
            self.pseudo_label_log_interval = self.train_cfg.get(
                'pseudo_label_log_interval', 50)
            self.pseudo_label_min_kept_per_image = self.train_cfg.get(
                'pseudo_label_min_kept_per_image', 0)
            self.soft_filter_box_weight = self.train_cfg.get(
                'soft_filter_box_weight', 1.2)
            self.soft_filter_cls_weight = self.train_cfg.get(
                'soft_filter_cls_weight', 0.8)
            self.soft_filter_high_score_thr = self.train_cfg.get(
                'soft_filter_high_score_thr', 0.6)
            self.soft_filter_high_score_relief = self.train_cfg.get(
                'soft_filter_high_score_relief', 0.35)
            self.soft_filter_stable_box_thr = self.train_cfg.get(
                'soft_filter_stable_box_thr', 0.5)
            self.soft_filter_min_weight = self.train_cfg.get(
                'soft_filter_min_weight', 0.1)
            self.soft_filter_high_score_min_weight = self.train_cfg.get(
                'soft_filter_high_score_min_weight', 0.35)
            self.pseudo_label_dynamic_thr_delta = self.train_cfg.get(
                'pseudo_label_dynamic_thr_delta', 0.02)
            self._pseudo_label_log_step = 0
            self._teacher = None
            self._student = None
            self._transformer = None

    @classmethod
    def from_config(cls, cfg):
        teacher_name = cfg['teacher']
        student_name = cfg['student']

        if cfg.get('teacher_cfg', None):
            merge_config({teacher_name: cfg['teacher_cfg']})
        if cfg.get('student_cfg', None):
            merge_config({student_name: cfg['student_cfg']})

        teacher = create(teacher_name)
        merge_config(cfg)
        student = create(student_name)
        train_cfg = cfg['train_cfg']
        test_cfg = cfg['test_cfg']
        RTDETRTransformer = cfg['RTDETRTransformer']
        return {
            'teacher': teacher,
            'student': student,
            'train_cfg': train_cfg,
            'test_cfg': test_cfg,
            'RTDETRTransformer': RTDETRTransformer
        }

    def forward_train(self, inputs, **kwargs):
        if isinstance(inputs, dict):
            iter_id = inputs['iter_id']
        elif isinstance(inputs, list):
            iter_id = inputs[-1]
        
        if iter_id == self.ema_start_iters:
            self.update_ema_model(momentum=0)
        elif iter_id > self.ema_start_iters:
            self.update_ema_model(momentum=self.momentum)
        if iter_id > self.ema_start_iters:
            data_sup_w, data_sup_s, data_unsup_w, data_unsup_s, _ = inputs

            if data_sup_w['image'].shape != data_sup_s['image'].shape:
                data_sup_w, data_sup_s = align_weak_strong_shape(data_sup_w,
                                                                 data_sup_s)

            if 'gt_bbox' in data_unsup_s.keys():
                del data_unsup_s['gt_bbox']
            if 'gt_class' in data_unsup_s.keys():
                del data_unsup_s['gt_class']
            if 'gt_class' in data_unsup_w.keys():
                del data_unsup_w['gt_class']
            if 'gt_bbox' in data_unsup_w.keys():
                del data_unsup_w['gt_bbox']
            for k, v in data_sup_s.items():
                if k in ['epoch_id']:
                    continue
                elif k in ['gt_class', 'gt_bbox', 'is_crowd']:
                    data_sup_s[k].extend(data_sup_w[k])
                else:
                    data_sup_s[k] = paddle.concat([v, data_sup_w[k]])

            loss = {}
            body_feats = self.student.backbone(data_sup_s)
            if self.student.neck is not None:
                body_feats = self.student.neck(body_feats)
            out_transformer = self.student.transformer(body_feats, None,
                                                       data_sup_s)
            sup_loss = self.student.detr_head(out_transformer, body_feats,
                                              data_sup_s)
            sup_loss.update({
                'loss': paddle.add_n(
                    [v for k, v in sup_loss.items() if 'log' not in k])
            })
            sup_loss = self._scale_loss_dict(sup_loss, self.sup_weight)
            sup_loss = {"sup_" + k: v for k, v in sup_loss.items()}

            loss.update(**sup_loss)
            unsup_loss = self.foward_unsup_train(data_unsup_w, data_unsup_s)
            unsup_loss.update({
                'loss': paddle.add_n(
                    [v for k, v in unsup_loss.items() if 'log' not in k])
            })
            unsup_loss = self._scale_loss_dict(unsup_loss, self.unsup_weight)
            unsup_loss = {"unsup_" + k: v for k, v in unsup_loss.items()}
            unsup_loss.update({
                'loss': paddle.add_n(
                    [v for k, v in unsup_loss.items() if 'log' not in k])
            })
            loss.update(**unsup_loss)
            loss.update({'loss': loss['sup_loss'] + loss['unsup_loss']})
        else:
            if iter_id == self.ema_start_iters:
                logger.info("start semi_supervised_traing")
            data_sup_w, data_sup_s, data_unsup_w, data_unsup_s, _ = inputs

            if data_sup_w['image'].shape != data_sup_s['image'].shape:
                data_sup_w, data_sup_s = align_weak_strong_shape(data_sup_w,
                                                                 data_sup_s)
            for k, v in data_sup_s.items():
                if k in ['epoch_id']:
                    continue
                elif k in ['gt_class', 'gt_bbox', 'is_crowd']:
                    data_sup_s[k].extend(data_sup_w[k])
                else:
                    data_sup_s[k] = paddle.concat([v, data_sup_w[k]])
            loss = {}
            sup_loss = self.student(data_sup_s)
            unsup_loss = {
                "unsup_" + k: v * paddle.to_tensor(0)
                for k, v in sup_loss.items()
            }
            sup_loss = {"sup_" + k: v for k, v in sup_loss.items()}
            loss.update(**sup_loss)
            unsup_loss.update({
                'loss': paddle.add_n(
                    [v * 0 for k, v in sup_loss.items() if 'log' not in k])
            })
            unsup_loss = {"unsup_" + k: v * 0 for k, v in unsup_loss.items()}
            loss.update(**unsup_loss)
            loss.update({'loss': loss['sup_loss']})
        return loss

    def _scale_loss_dict(self, loss_dict, weight):
        return {
            k: v * weight if 'log' not in k else v
            for k, v in loss_dict.items()
        }

    def _summarize_pseudo_scores(self, score_list):
        total_count = 0
        total_score = 0.0
        non_empty_images = 0
        for score in score_list:
            if score is None or score.shape[0] == 0:
                continue
            sample_score = score.max(-1) if len(score.shape) > 1 else score
            total_count += int(sample_score.shape[0])
            total_score += float(sample_score.sum().numpy())
            non_empty_images += 1

        mean_score = total_score / total_count if total_count > 0 else 0.0
        return {
            'count': total_count,
            'mean_score': mean_score,
            'non_empty_images': non_empty_images
        }

    def _log_pseudo_label_stats(self,
                                initial_scores,
                                final_scores,
                                final_thr,
                                rescued_count=0):
        self._pseudo_label_log_step += 1
        if self.pseudo_label_log_interval <= 0:
            return
        if self._pseudo_label_log_step % self.pseudo_label_log_interval != 0:
            return

        initial_stats = self._summarize_pseudo_scores(initial_scores)
        final_stats = self._summarize_pseudo_scores(final_scores)
        keep_rate = 0.0
        if initial_stats['count'] > 0:
            keep_rate = final_stats['count'] / initial_stats['count']

        logger.info(
            "[PseudoLabelStats] step=%d initial_count=%d initial_mean=%.4f "
            "final_count=%d final_mean=%.4f keep_rate=%.4f "
            "initial_non_empty=%d final_non_empty=%d final_thr=%.2f "
            "rescued_count=%d min_kept=%d",
            self._pseudo_label_log_step,
            initial_stats['count'],
            initial_stats['mean_score'],
            final_stats['count'],
            final_stats['mean_score'],
            keep_rate,
            initial_stats['non_empty_images'],
            final_stats['non_empty_images'],
            float(final_thr),
            rescued_count,
            self.pseudo_label_min_kept_per_image)

    def _compute_adaptive_final_thr(self, score, base_thr):
        if score.shape[0] == 0:
            return float(base_thr)

        mean_score = float(score.mean().numpy())
        delta = float(self.pseudo_label_dynamic_thr_delta)
        adaptive_thr = base_thr + 0.5 * (mean_score - base_thr)
        adaptive_thr = min(base_thr + delta, adaptive_thr)
        adaptive_thr = max(base_thr - delta, adaptive_thr)
        return adaptive_thr

    def foward_unsup_train(self, data_unsup_w, data_unsup_s):

        with paddle.no_grad():
            body_feats = self.teacher.backbone(data_unsup_w)
            if self.teacher.neck is not None:
                body_feats = self.teacher.neck(body_feats, is_teacher=True)
            out_transformer = self.teacher.transformer(
                body_feats, None, data_unsup_w, is_teacher=True)
            
            # 第一阶段：标准预测
            preds = self.teacher.detr_head(out_transformer, body_feats)

            # 🚨 一次性底层结构探针
            if not hasattr(self, '_printed_probe'):
                print(f"\n=======================================================", flush=True)
                print(f"🕵️ [底层结构探针] 正在侦测架构输出类型...", flush=True)
                print(f"👉 preds 类型: {type(preds)}", flush=True)
                if isinstance(preds, dict):
                    print(f"👉 keys: {list(preds.keys())}", flush=True)
                elif isinstance(preds, (list, tuple)):
                    print(f"👉 长度: {len(preds)}, 元素 shape: {[getattr(x, 'shape', 'NoShape') for x in preds]}", flush=True)
                print(f"=======================================================\n", flush=True)
                self._printed_probe = True

            # 第二阶段：特征扰动 (💡 提点修改：引入 Dropout 掩码 + 高斯噪声的混合扰动)
            noise_std = 0.05  
            dropout_rate = 0  # 随机丢弃 10% 的特征
            
            if isinstance(out_transformer, paddle.Tensor):
                noise = paddle.randn(out_transformer.shape, dtype=out_transformer.dtype) * noise_std
                mask = paddle.nn.functional.dropout(paddle.ones_like(out_transformer), p=dropout_rate, training=True)
                out_transformer_noisy = (out_transformer + noise) * mask
            elif isinstance(out_transformer, (list, tuple)):
                out_transformer_noisy = [
                    ((feat + paddle.randn(feat.shape, dtype=feat.dtype) * noise_std) * paddle.nn.functional.dropout(paddle.ones_like(feat), p=dropout_rate, training=True)) if isinstance(feat, paddle.Tensor) else feat 
                    for feat in out_transformer
                ]
            else:
                out_transformer_noisy = out_transformer

            # 第三阶段：扰动后的二次预测
            preds_noisy = self.teacher.detr_head(out_transformer_noisy, body_feats)
            
            # =====================================================================
            # 💡 核心自适应解析逻辑
            # =====================================================================
            logits_1, boxes_1 = None, None
            logits_2, boxes_2 = None, None
            is_dict_format = False
            is_tuple_format = None

            if isinstance(preds, dict):
                if 'pred_logits' in preds and 'pred_boxes' in preds:
                    logits_1, boxes_1 = preds['pred_logits'], preds['pred_boxes']
                    logits_2, boxes_2 = preds_noisy['pred_logits'], preds_noisy['pred_boxes']
                    is_dict_format = True
            elif isinstance(preds, (list, tuple)) and len(preds) >= 2:
                if hasattr(preds[0], 'shape') and preds[0].shape[-1] == 4:
                    boxes_1, logits_1 = preds[0], preds[1]
                    boxes_2, logits_2 = preds_noisy[0], preds_noisy[1]
                    is_tuple_format = 'boxes_first'
                elif hasattr(preds[1], 'shape') and preds[1].shape[-1] == 4:
                    logits_1, boxes_1 = preds[0], preds[1]
                    logits_2, boxes_2 = preds_noisy[0], preds_noisy[1]
                    is_tuple_format = 'logits_first'

            # 第四阶段：计算不确定性并执行【连续权重软过滤】
            if logits_1 is not None and boxes_1 is not None:
                prob_1 = F.sigmoid(logits_1)
                prob_2 = F.sigmoid(logits_2)
                cls_uncertainty = paddle.abs(prob_1 - prob_2).max(axis=-1)
                
                # 基于批量 GIoU 计算框不确定性 (💡 提点修改：从 IoU 升级为 GIoU)
                b1_x1, b1_y1 = boxes_1[:, :, 0] - boxes_1[:, :, 2] / 2, boxes_1[:, :, 1] - boxes_1[:, :, 3] / 2
                b1_x2, b1_y2 = boxes_1[:, :, 0] + boxes_1[:, :, 2] / 2, boxes_1[:, :, 1] + boxes_1[:, :, 3] / 2
                b2_x1, b2_y1 = boxes_2[:, :, 0] - boxes_2[:, :, 2] / 2, boxes_2[:, :, 1] - boxes_2[:, :, 3] / 2
                b2_x2, b2_y2 = boxes_2[:, :, 0] + boxes_2[:, :, 2] / 2, boxes_2[:, :, 1] + boxes_2[:, :, 3] / 2
                
                inter_x1 = paddle.maximum(b1_x1, b2_x1)
                inter_y1 = paddle.maximum(b1_y1, b2_y1)
                inter_x2 = paddle.minimum(b1_x2, b2_x2)
                inter_y2 = paddle.minimum(b1_y2, b2_y2)
                
                inter_w = paddle.clip(inter_x2 - inter_x1, min=0)
                inter_h = paddle.clip(inter_y2 - inter_y1, min=0)
                inter_area = inter_w * inter_h
                
                area1 = boxes_1[:, :, 2] * boxes_1[:, :, 3]
                area2 = boxes_2[:, :, 2] * boxes_2[:, :, 3]
                union_area = area1 + area2 - inter_area + 1e-6
                
                iou = inter_area / union_area
                
                # 引入 GIoU 计算包围框 (Enclosing Box)
                enclose_x1 = paddle.minimum(b1_x1, b2_x1)
                enclose_y1 = paddle.minimum(b1_y1, b2_y1)
                enclose_x2 = paddle.maximum(b1_x2, b2_x2)
                enclose_y2 = paddle.maximum(b1_y2, b2_y2)

                enclose_w = paddle.clip(enclose_x2 - enclose_x1, min=0)
                enclose_h = paddle.clip(enclose_y2 - enclose_y1, min=0)
                enclose_area = enclose_w * enclose_h + 1e-6

                giou = iou - (enclose_area - union_area) / enclose_area
                # GIoU 的范围是 [-1, 1]，完全重合是 1。映射到 [0, 1] 的不确定性：
                box_uncertainty = (1.0 - giou) / 2.0  
                
                # -----------------------------------------------------------------
                # 🧠 一致性分数校准机制 (Consistency-based Score Calibration)
                # -----------------------------------------------------------------
                tau_u_cls = 0.35  # 起始惩罚线 (分类)
                tau_u_box = 0.40  # 起始惩罚线 (框形变)
                
                # 计算超出门槛的边际
                cls_margin = paddle.clip(cls_uncertainty - tau_u_cls, min=0.0)
                box_margin = paddle.clip(box_uncertainty - tau_u_box, min=0.0)

                # 更偏向 box 稳定性的软过滤，减轻分类轻微波动对高分框的误杀
                combined_penalty = self.soft_filter_cls_weight * cls_margin + \
                    self.soft_filter_box_weight * box_margin
                base_score = prob_1.max(axis=-1)
                high_score_relief = paddle.clip(
                    (base_score - self.soft_filter_high_score_thr) /
                    max(1e-6, 1.0 - self.soft_filter_high_score_thr),
                    min=0.0,
                    max=1.0)
                combined_penalty = combined_penalty * (
                    1.0 - self.soft_filter_high_score_relief *
                    high_score_relief)

                # 计算基础信任权重 [0.0, 1.0]
                weight = paddle.exp(-combined_penalty)
                stable_high_score = paddle.logical_and(
                    base_score > self.soft_filter_high_score_thr,
                    box_uncertainty < self.soft_filter_stable_box_thr)
                min_weight = paddle.full_like(
                    weight, self.soft_filter_min_weight)
                min_weight = paddle.where(
                    stable_high_score,
                    paddle.full_like(
                        weight, self.soft_filter_high_score_min_weight),
                    min_weight)
                weight = paddle.maximum(weight, min_weight)

                # ==========================================
                # 🚀 [终极提点杀招]：双向动态缩放 (Reward & Penalty)
                # ==========================================
                # 如果 weight > 0.90 (极度稳定)，我们给予最多 1.2 倍的分数奖励！
                # 这能把 prob=0.45 的极稳漏网之鱼提分到 0.54，从而顺利通过后续的 filter_invalid 阈值！
                # 如果 weight <= 0.90，则正常执行降权惩罚。

                scale_factor = paddle.where(
                    weight > 0.90,
                    1.0 + (weight - 0.90) * 2.0,
                    weight)

                # 将缩放因子施加到概率上，并逆运算回 Logits
                prob_new = prob_1 * scale_factor.unsqueeze(-1)
                prob_new = paddle.clip(prob_new, 1e-6, 1.0 - 1e-6)
                new_logits = paddle.log(prob_new / (1.0 - prob_new))

                # 🛡️ 智能组装回原始格式
                if is_dict_format:
                    preds['pred_logits'] = new_logits
                elif is_tuple_format == 'boxes_first':
                    preds = (preds[0], new_logits) + tuple(preds[2:]) if isinstance(preds, tuple) else [preds[0], new_logits] + preds[2:]
                elif is_tuple_format == 'logits_first':
                    preds = (new_logits, preds[1]) + tuple(preds[2:]) if isinstance(preds, tuple) else [new_logits, preds[1]] + preds[2:]
                
                # =====================================================================
                # 监控与画图模块 (三色红绿灯版)
                # =====================================================================
                if not hasattr(self, '_debug_step'):
                    self._debug_step = 0
                if not hasattr(self, '_last_save_step'):
                    self._last_save_step = -86 
                
                self._debug_step += 1
                
                # 降低门槛，让我们看清哪些框被打折了
                CONF_THRESHOLD = 0.50  
                
                high_conf_mask = prob_1.max(axis=-1) > CONF_THRESHOLD
                total_high_conf = int(high_conf_mask.sum().numpy())
                
                # 每 86 步例行公事汇报
                if self._debug_step % 86 == 0:
                    current_max_score = float(prob_1.max().numpy())
                    killed_count = int(paddle.logical_and(high_conf_mask, weight == 0.0).sum().numpy())
                    discount_count = int(paddle.logical_and(high_conf_mask, paddle.logical_and(weight > 0.0, weight < 1.0)).sum().numpy())
                    
                    print(f"\n=======================================================", flush=True)
                    print(f"🚀 [SSOD 核心运转] 第 {self._debug_step} 次前向传播 (软过滤开启)！", flush=True)
                    print(f"📊 当前 Teacher 原始最高分: {current_max_score:.4f}", flush=True)
                    if total_high_conf > 0:
                        print(f"🎯 候选框: {total_high_conf} 个 | 降权打折: {discount_count} 个 | 彻底击杀: {killed_count} 个", flush=True)
                    print(f"=======================================================\n", flush=True)

                # 📸 精准抓拍逻辑
                if total_high_conf > 0 and (self._debug_step - self._last_save_step) >= 86:
                    save_dir = "ssod_debug_images"
                    os.makedirs(save_dir, exist_ok=True)
                    batch_size = data_unsup_w['image'].shape[0]
                    saved_this_time = False
                    
                    for b_idx in range(batch_size):
                        hc_mask_np = high_conf_mask[b_idx].numpy()
                        if hc_mask_np.sum() == 0:
                            continue
                            
                        img_tensor = data_unsup_w['image'][b_idx]
                        h_img, w_img = img_tensor.shape[1], img_tensor.shape[2]
                        
                        img_np = img_tensor.numpy().transpose(1, 2, 0)
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        img_np = (img_np * std + mean) * 255.0
                        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                        
                        b1_np = boxes_1[b_idx].numpy()
                        weight_np = weight[b_idx].numpy()
                        box_unc_np = box_uncertainty[b_idx].numpy()
                        
                        for i in range(len(b1_np)):
                            if hc_mask_np[i]:
                                cx, cy, bw, bh = b1_np[i]
                                x1 = int((cx - bw / 2) * w_img)
                                y1 = int((cy - bh / 2) * h_img)
                                x2 = int((cx + bw / 2) * w_img)
                                y2 = int((cy + bh / 2) * h_img)
                                
                                w_val = float(weight_np[i])
                                b_val = float(box_unc_np[i])
                                
                                # 🔴 彻底击杀 (权重降至 0)
                                if w_val == 0.0:
                                    cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                    cv2.putText(img_np, f"Killed (B:{b_val:.2f})", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                # 🟠 降权打折 (权重在 0 到 1 之间)
                                elif w_val < 1.0:
                                    cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 165, 255), 3) # BGR 中的橙色
                                    cv2.putText(img_np, f"Discount W:{w_val:.2f} (B:{b_val:.2f})", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                                # 🟢 完全信任 (权重为 1.0)
                                else:
                                    cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                    cv2.putText(img_np, f"Valid (B:{b_val:.2f})", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                
                        save_path = os.path.join(save_dir, f"step_{self._debug_step}_batch{b_idx}.jpg")
                        cv2.imwrite(save_path, img_np)
                        saved_this_time = True
                            
                    if saved_this_time:
                        self._last_save_step = self._debug_step 
                        print(f"📸 [SSOD 权重抓拍] 目标状态已存档至 {save_dir}！", flush=True)

            # =====================================================================
            # 回归原生后处理逻辑
            # =====================================================================
            bbox, bbox_num = self.teacher.post_process_semi(preds)
            
        self.place = body_feats[0].place

        proposal_bbox_list = bbox[:, -4:]
        proposal_bbox_list = proposal_bbox_list.split(
            tuple(np.array(bbox_num)), 0)

        proposal_label_list = paddle.cast(bbox[:, :1], np.float32)
        proposal_label_list = proposal_label_list.split(
            tuple(np.array(bbox_num)), 0)
        proposal_score_list = paddle.cast(bbox[:, 1:self.num_classes + 1],
                                          np.float32)
        proposal_score_list = proposal_score_list.split(
            tuple(np.array(bbox_num)), 0)
            
        proposal_bbox_list = [
            paddle.to_tensor(
                p, place=self.place) for p in proposal_bbox_list
        ]
        proposal_label_list = [
            paddle.to_tensor(
                p, place=self.place) for p in proposal_label_list
        ]
        
        if isinstance(self.train_cfg['pseudo_label_initial_score_thr'], float):
            thr = self.train_cfg['pseudo_label_initial_score_thr']
        else:
            raise NotImplementedError(
                "Dynamic Threshold is not implemented yet.")
        proposal_bbox_list, proposal_label_list, proposal_score_list = list(
            zip(* [
                filter_invalid(
                    proposal[:, :4],
                    proposal_label,
                    proposal_score,
                    thr=thr,
                    min_size=self.train_cfg['min_pseduo_box_size'], )
                for proposal, proposal_label, proposal_score in
                zip(proposal_bbox_list, proposal_label_list,
                    proposal_score_list)
            ]))

        teacher_bboxes = list(proposal_bbox_list)
        teacher_labels = proposal_label_list
        teacher_info = [teacher_bboxes, teacher_labels]
        student_unsup = data_unsup_s
        return self.compute_pseudo_label_loss(student_unsup, teacher_info,
                                              proposal_score_list)

    def compute_pseudo_label_loss(self, student_unsup, teacher_info,
                                  proposal_score_list):

        pseudo_bboxes = list(teacher_info[0])
        pseudo_labels = list(teacher_info[1])
        final_thr = self.train_cfg.get(
            'pseudo_label_final_score_thr',
            self.train_cfg['pseudo_label_initial_score_thr'])
        losses = dict()
        filtered_bboxes = []
        filtered_labels = []
        filtered_scores = []
        rescued_count = 0
        dynamic_thr_values = []
        for i in range(len(pseudo_bboxes)):
            if pseudo_labels[i].shape[0] == 0:
                filtered_bboxes.append(paddle.zeros([0, 4], dtype='float32'))
                filtered_labels.append(paddle.zeros([0, 1], dtype='int32'))
                filtered_scores.append(paddle.zeros([0, 1], dtype='float32'))
                continue

            bbox = paddle.cast(pseudo_bboxes[i][:, :4], 'float32')
            label = paddle.cast(pseudo_labels[i], 'int32')
            score = paddle.cast(
                proposal_score_list[i].max(-1).unsqueeze(-1), 'float32')

            if final_thr is not None and score.shape[0] > 0:
                adaptive_thr = self._compute_adaptive_final_thr(score, final_thr)
                dynamic_thr_values.append(adaptive_thr)
                keep = score.squeeze(-1) >= adaptive_thr
                if self.pseudo_label_min_kept_per_image > 0 and \
                        int(keep.sum().numpy()) < self.pseudo_label_min_kept_per_image:
                    topk = min(self.pseudo_label_min_kept_per_image,
                               int(score.shape[0]))
                    _, topk_idx = paddle.topk(score.squeeze(-1), k=topk)
                    rescue_mask = F.one_hot(
                        topk_idx, num_classes=int(score.shape[0])).sum(
                            axis=0).astype('bool')
                    rescued_count += max(
                        0,
                        int((paddle.logical_and(rescue_mask, ~keep)).sum()
                            .numpy()))
                    keep = paddle.logical_or(keep, rescue_mask)
                bbox = bbox[keep]
                label = label[keep]
                score = score[keep]

            filtered_bboxes.append(bbox)
            filtered_labels.append(label)
            filtered_scores.append(score)

        pseudo_bboxes = filtered_bboxes
        pseudo_labels = filtered_labels
        logged_thr = final_thr
        if dynamic_thr_values:
            logged_thr = sum(dynamic_thr_values) / len(dynamic_thr_values)
        self._log_pseudo_label_stats(
            proposal_score_list, filtered_scores, logged_thr, rescued_count)
        student_unsup.update({
            'gt_bbox': pseudo_bboxes,
            'gt_class': pseudo_labels
        })
        has_pseudo = any(bbox.shape[0] > 0 for bbox in pseudo_bboxes)
        if not has_pseudo:  #input fake data when there are no pseudo labels
            pseudo_bboxes[0] = paddle.ones([1, 4]) - 0.5
            pseudo_labels[0] = paddle.ones([1, 1]).astype('int32')
            student_unsup.update({
                'gt_bbox': pseudo_bboxes,
                'gt_class': pseudo_labels
            })
            body_feats = self.student.backbone(student_unsup)
            if self.student.neck is not None:
                body_feats = self.student.neck(body_feats)
            out_transformer = self.student.transformer(body_feats, None,
                                                       student_unsup)
            losses = self.student.detr_head(out_transformer, body_feats,
                                            student_unsup)
            for n, v in losses.items():
                losses[n] = v * 0
        else:
            gt_bbox = []
            gt_class = []
            images = []
            proposal_score = []
            for i in range(len(pseudo_bboxes)):
                if pseudo_labels[i].shape[0] == 0:
                    continue
                else:
                    proposal_score.append(filtered_scores[i])
                    gt_class.append(pseudo_labels[i])
                    gt_bbox.append(pseudo_bboxes[i])
                    images.append(student_unsup['image'][i])
            images = paddle.stack(images)
            student_unsup.update({
                'image': images,
                'gt_bbox': gt_bbox,
                'gt_class': gt_class
            })
            body_feats = self.student.backbone(student_unsup)
            if self.student.neck is not None:
                body_feats = self.student.neck(body_feats)
            out_transformer = self.student.transformer(body_feats, None,
                                                       student_unsup)
            student_unsup.update({'gt_score': proposal_score})
            losses = self.student.detr_head(out_transformer, body_feats,
                                            student_unsup)
        return losses


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return paddle.stack(b, axis=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return paddle.stack(b, axis=-1)


def get_size_with_aspect_ratio(image_size, size, max_size=None):
    w, h = image_size
    if max_size is not None:
        min_original_size = float(min((w, h)))
        max_original_size = float(max((w, h)))
        if max_original_size / min_original_size * size > max_size:
            size = int(round(max_size * min_original_size / max_original_size))

    if (w <= h and w == size) or (h <= w and h == size):
        return (w, h)

    if w < h:
        ow = size
        oh = int(size * h / w)
    else:
        oh = size
        ow = int(size * w / h)

    return (ow, oh)


def align_weak_strong_shape(data_weak, data_strong):
    shape_x = data_strong['image'].shape[2]
    shape_y = data_strong['image'].shape[3]

    target_size = [shape_x, shape_y]
    data_weak['image'] = F.interpolate(
        data_weak['image'],
        size=target_size,
        mode='bilinear',
        align_corners=False)
    return data_weak, data_strong
