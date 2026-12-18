import torch
from torch import nn
from torch.nn import functional as F

def block(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),
                         nn.Conv2d(o,o,3,1,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())

class OutlineNet(nn.Module):
    """Foreground and object-boundary maps; no text/number recognition heads."""
    def __init__(self):
        super().__init__()
        self.e0=block(3,12);self.e1=block(12,24,2);self.e2=block(24,40,2);self.e3=block(40,64,2);self.center=block(64,80,2)
        self.d3=block(80+64,56);self.d2=block(56+40,36);self.d1=block(36+24,24);self.d0=block(24+12,12)
        self.head=nn.Conv2d(12,2,1)
    def forward(self,x):
        a=self.e0(x);b=self.e1(a);c=self.e2(b);d=self.e3(c);z=self.center(d)
        z=self.d3(torch.cat((F.interpolate(z,size=d.shape[-2:],mode='bilinear',align_corners=False),d),1))
        z=self.d2(torch.cat((F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c),1))
        z=self.d1(torch.cat((F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
        return self.head(self.d0(torch.cat((F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1)))
