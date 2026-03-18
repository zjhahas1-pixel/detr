import paddle

# 修改为你的文件实际路径
state_path = 'output/best_model.pdstates' 

try:
    # 加载状态字典
    states = paddle.load(state_path)
    
    # PaddleDetection 通常将 epoch 信息存在 'epoch' 或 'epoch_id' 字段中
    if 'epoch' in states:
        print(f"✅ Best Model 所在的 Epoch 是: {states['epoch']}")
    elif 'epoch_id' in states:
        print(f"✅ Best Model 所在的 Epoch 是: {states['epoch_id']}")
    else:
        print("⚠️ 未找到明确的 epoch 字段，文件内容如下：")
        print(states.keys())
        
except Exception as e:
    print(f"❌ 读取失败: {e}")