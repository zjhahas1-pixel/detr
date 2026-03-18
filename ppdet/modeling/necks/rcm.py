import paddle
import paddle.nn as nn
import paddle.nn.functional as F

class RCA(nn.Layer):
    """Rectangular Self-Calibration Attention (RCA) - Paddle Version"""
    def __init__(self, inp, kernel_size=7):
        super().__init__()
        # Paddle 中使用 AdaptiveAvgPool2D
        self.pool_h = nn.AdaptiveAvgPool2D((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2D((1, None))
        
        # 形状自校准
        self.conv_hw = nn.Conv2D(inp, inp, kernel_size=(kernel_size, 1), padding=(kernel_size//2, 0), groups=inp)
        self.conv_wh = nn.Conv2D(inp, inp, kernel_size=(1, kernel_size), padding=(0, kernel_size//2), groups=inp)
        
        self.excite = nn.Sequential(
            nn.Conv2D(inp, inp, kernel_size=1),
            nn.BatchNorm2D(inp),
            nn.ReLU(),
            nn.Conv2D(inp, inp, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 1. 轴向全局上下文
        x_h = self.pool_h(x)
        x_w = self.pool_w(x)
        
        # 2. 形状自校准
        x_h = self.conv_hw(x_h)
        x_w = self.conv_wh(x_w)
        
        # 3. 特征恢复与融合
        # 注意：Paddle 的 interpolate 需要指定 align_corners
        att = F.interpolate(x_h, size=x.shape[2:], mode='bilinear', align_corners=True) + \
              F.interpolate(x_w, size=x.shape[2:], mode='bilinear', align_corners=True)
        
        return x * self.excite(att)

class RCM(nn.Layer):
    """Rectangular Self-Calibration Module (RCM) - Paddle Version"""
    def __init__(self, c1, c2, n=1, e=0.5, kernel_size=7):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2D(c1, c_, 1, 1)
        self.cv2 = nn.Conv2D(c1, c_, 1, 1)
        
        # 使用 LayerList 替代 ModuleList
        self.m = nn.Sequential(*(RCA(c_, kernel_size=kernel_size) for _ in range(n)))
        
        self.cv3 = nn.Conv2D(c_, c2, 1, 1)
        self.downsample = nn.Identity() if c1 == c2 else nn.Conv2D(c1, c2, 1, 1)

    def forward(self, x):
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x)) + self.downsample(x)