# ppdet/modeling/backbones/irmb.py

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from ppdet.core.workspace import register, serializable
from paddle.nn.initializer import TruncatedNormal, Constant

# 初始化器
trun_normal_ = TruncatedNormal(std=.02)
zeros_ = Constant(value=0.)
ones_ = Constant(value=1.)

def drop_path(x, drop_prob=0., training=False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = paddle.to_tensor(keep_prob) + paddle.rand(shape)
    random_tensor = paddle.floor(random_tensor)
    output = x.divide(paddle.to_tensor(keep_prob)) * random_tensor
    return output

class DropPath(nn.Layer):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class LayerNorm(nn.Layer):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = paddle.create_parameter(
            shape=[normalized_shape],
            dtype='float32',
            default_initializer=ones_)
        self.bias = paddle.create_parameter(
            shape=[normalized_shape],
            dtype='float32',
            default_initializer=zeros_)
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        else:
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / paddle.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class ConvBNAct(nn.Layer):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1, act_layer=nn.Silu):
        super().__init__()
        self.conv = nn.Conv2D(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                              padding=kernel_size // 2, groups=groups, bias_attr=False)
        self.bn = nn.BatchNorm2D(out_channels)
        self.act = act_layer() if act_layer is not None else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class MLP(nn.Layer):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2D(dim, hidden_dim, 1)
        self.act = nn.Silu()
        self.fc2 = nn.Conv2D(hidden_dim, dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

class iRMB_Block(nn.Layer):
    def __init__(self, dim, mlp_ratio=4, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        # 1. Spatial Mixing (Inverted Residual like)
        self.norm1 = nn.BatchNorm2D(dim)
        # iRMB 核心：使用 Window Attention 或 简单的 Depthwise Conv 来做 Spatial Mixing
        # 为了兼容性，这里实现一个高效的 Inverted Residual 结构作为 Lite Global Attention
        self.spatial = ConvBNAct(dim, dim, kernel_size=3, groups=dim) # Depthwise
        
        # 2. Channel Mixing (MLP)
        self.norm2 = nn.BatchNorm2D(dim)
        self.mlp = MLP(dim, mlp_ratio)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # Layer Scale
        self.layer_scale_1 = paddle.create_parameter(
            shape=[dim, 1, 1], dtype='float32', 
            default_initializer=Constant(layer_scale_init_value))
        self.layer_scale_2 = paddle.create_parameter(
            shape=[dim, 1, 1], dtype='float32', 
            default_initializer=Constant(layer_scale_init_value))

    def forward(self, x):
        # 模拟 Transformer 结构但用 CNN 实现
        shortcut = x
        x = self.norm1(x)
        x = self.spatial(x) 
        x = shortcut + self.drop_path(self.layer_scale_1 * x)
        
        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = shortcut + self.drop_path(self.layer_scale_2 * x)
        return x

class BasicLayer(nn.Layer):
    def __init__(self, dim, depth, mlp_ratio=4., drop_path=0.):
        super().__init__()
        self.blocks = nn.LayerList([
            iRMB_Block(dim, mlp_ratio, drop_path[i] if isinstance(drop_path, list) else drop_path)
            for i in range(depth)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

class PatchEmbed(nn.Layer):
    def __init__(self, in_chans=3, embed_dim=24, stride=2):
        super().__init__()
        self.proj = nn.Conv2D(in_chans, embed_dim, 3, stride=stride, padding=1)
        self.norm = nn.BatchNorm2D(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x))

@register
@serializable
class iRMB(nn.Layer):
    def __init__(self, layers=[2, 2, 6, 2], embed_dims=[48, 96, 192, 384], mlp_ratios=[4, 4, 4, 4], drop_path_rate=0.):
        super().__init__()
        self.num_layers = len(layers)
        self.embed_dims = embed_dims
        
        # Patch Embeddings (Downsampling)
        self.patch_embeds = nn.LayerList()
        self.patch_embeds.append(PatchEmbed(3, embed_dims[0], stride=4)) # Stem
        for i in range(1, self.num_layers):
            self.patch_embeds.append(PatchEmbed(embed_dims[i-1], embed_dims[i], stride=2))
        
        # Stages
        dpr = [x.item() for x in paddle.linspace(0, drop_path_rate, sum(layers))]
        self.stages = nn.LayerList()
        for i in range(self.num_layers):
            self.stages.append(
                BasicLayer(embed_dims[i], layers[i], mlp_ratios[i], dpr[sum(layers[:i]):sum(layers[:i+1])])
            )
            
        # DETR 需要的输出特征索引 (通常是 C3, C4, C5)
        self.out_indices = [1, 2, 3] 

    def forward(self, x):
        outs = []
        for i in range(self.num_layers):
            if i == 0:
                x = self.patch_embeds[i](x)
            else:
                x = self.patch_embeds[i](x)
            
            x = self.stages[i](x)
            
            if i in self.out_indices:
                outs.append(x)
        return outs

    @property
    def out_shape(self):
        return [
            {'channels': self.embed_dims[i], 'stride': 4 * 2**i}
            for i in self.out_indices
        ]