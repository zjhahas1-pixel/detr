import paddle
import paddle.nn as nn
import paddle.nn.functional as F

class SAMS(nn.Layer):
    """
    Split-Head Aggregation Module (SAMS)
    用于替代普通的 1x1 Conv 投影层，增强特征表达能力。
    """
    def __init__(self, in_channels, out_channels, heads=4, groups=1):
        super(SAMS, self).__init__()
        self.heads = heads
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 确保通道数能被头数整除
        assert in_channels % heads == 0, "Input channels must be divisible by heads"
        assert out_channels % heads == 0, "Output channels must be divisible by heads"
        
        self.mid_channels = in_channels // heads
        self.out_head_channels = out_channels // heads

        # 为每个 Head 定义独立的变换层
        # 这里我们稍微加强一点：不仅仅是 1x1，加上 3x3 dw-conv 捕捉上下文
        self.head_convs = nn.LayerList()
        for _ in range(heads):
            self.head_convs.append(nn.Sequential(
                # 1. 降维/特征变换
                nn.Conv2D(self.mid_channels, self.out_head_channels, 1, bias_attr=False),
                nn.BatchNorm2D(self.out_head_channels),
                nn.Silu(),
                # 2. 局部上下文感知 (这是 Base 没有的优势)
                nn.Conv2D(self.out_head_channels, self.out_head_channels, 3, padding=1, groups=self.out_head_channels, bias_attr=False),
                nn.BatchNorm2D(self.out_head_channels),
                nn.Silu()
            ))
            
        # 最后的融合层
        self.proj = nn.Conv2D(out_channels, out_channels, 1)

    def forward(self, x):
        # x: [B, C, H, W]
        # 1. Split: 将输入切分为多个 Head
        chunks = paddle.split(x, num_or_sections=self.heads, axis=1)
        
        # 2. Transform: 每个 Head 独立处理
        out_chunks = []
        for i, chunk in enumerate(chunks):
            out_chunks.append(self.head_convs[i](chunk))
            
        # 3. Aggregate: 拼接回去
        x_out = paddle.concat(out_chunks, axis=1)
        
        # 4. Final Projection: 融合信息
        x_out = self.proj(x_out)
        
        # 残差连接 (如果维度匹配)
        if self.in_channels == self.out_channels:
            x_out = x_out + x
            
        return x_out