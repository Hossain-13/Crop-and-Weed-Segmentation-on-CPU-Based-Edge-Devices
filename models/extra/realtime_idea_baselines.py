
from __future__ import annotations
from typing import Sequence
import torch
from torch import nn
import torch.nn.functional as F

def _make_divisible(v:int, divisor:int=8)->int:
    return max(divisor, int(v+divisor/2)//divisor*divisor)

class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch:int, out_ch:int, k:int=3, stride:int=1, groups:int=1, act:bool=True):
        layers=[nn.Conv2d(in_ch,out_ch,k,stride,k//2,groups=groups,bias=False), nn.BatchNorm2d(out_ch)]
        if act: layers.append(nn.ReLU(inplace=False))
        super().__init__(*layers)

class DSConv(nn.Sequential):
    def __init__(self,in_ch:int,out_ch:int,k:int=3,stride:int=1,act:bool=True):
        super().__init__(ConvBNAct(in_ch,in_ch,k,stride,groups=in_ch), ConvBNAct(in_ch,out_ch,1,1,act=act))

class ResidualDSBlock(nn.Module):
    def __init__(self,ch:int,expansion:float=1.5,dropout:float=0.0):
        super().__init__(); mid=_make_divisible(int(ch*expansion),8)
        self.block=nn.Sequential(ConvBNAct(ch,mid,1), ConvBNAct(mid,mid,3,groups=mid), nn.Dropout2d(dropout) if dropout>0 else nn.Identity(), ConvBNAct(mid,ch,1,act=False))
        self.act=nn.ReLU(inplace=False)
    def forward(self,x): return self.act(x+self.block(x))

def _upsample(x,ref): return F.interpolate(x,size=ref.shape[-2:],mode='bilinear',align_corners=False)

class SPPM(nn.Module):
    def __init__(self,in_ch:int,out_ch:int,pool_sizes:Sequence[int]=(1,2,4)):
        super().__init__(); bc=max(8,out_ch//len(pool_sizes))
        self.branches=nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s),ConvBNAct(in_ch,bc,1)) for s in pool_sizes])
        self.local=ConvBNAct(in_ch,out_ch,1); self.project=ConvBNAct(out_ch+bc*len(pool_sizes),out_ch,1)
    def forward(self,x):
        outs=[self.local(x)]
        for b in self.branches: outs.append(F.interpolate(b(x),size=x.shape[-2:],mode='bilinear',align_corners=False))
        return self.project(torch.cat(outs,1))

class UAFM(nn.Module):
    def __init__(self,high_ch:int,low_ch:int,out_ch:int):
        super().__init__(); self.hp=ConvBNAct(high_ch,out_ch,1); self.lp=ConvBNAct(low_ch,out_ch,1)
        self.spatial=nn.Sequential(nn.Conv2d(4,1,7,padding=3),nn.Sigmoid()); hidden=max(8,out_ch//8)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(out_ch,hidden,1),nn.ReLU(inplace=False),nn.Conv2d(hidden,out_ch,1),nn.Sigmoid())
        self.out=DSConv(out_ch,out_ch)
    def forward(self,h,l):
        h=self.hp(h); l=_upsample(self.lp(l),h)
        stats=torch.cat([h.mean(1,keepdim=True),h.amax(1,keepdim=True),l.mean(1,keepdim=True),l.amax(1,keepdim=True)],1)
        g=self.spatial(stats)*self.channel(h+l)
        return self.out(h*g + l*(1-g))

class PPLiteSegAgri(nn.Module):
    def __init__(self,num_classes=3,input_channels=5,channels=(16,32,64,96,128),decoder_ch=64,dropout=0.03):
        super().__init__(); c1,c2,c3,c4,c5=channels
        self.stem=nn.Sequential(ConvBNAct(input_channels,c1,3,2),DSConv(c1,c2,3,2))
        self.s8=nn.Sequential(DSConv(c2,c3,3,2),ResidualDSBlock(c3,dropout=dropout))
        self.s16=nn.Sequential(DSConv(c3,c4,3,2),ResidualDSBlock(c4,dropout=dropout))
        self.s32=nn.Sequential(DSConv(c4,c5,3,2),ResidualDSBlock(c5,dropout=dropout),ResidualDSBlock(c5,dropout=dropout))
        self.sppm=SPPM(c5,decoder_ch); self.f16=UAFM(c4,decoder_ch,decoder_ch); self.f8=UAFM(c3,decoder_ch,decoder_ch); self.f4=UAFM(c2,decoder_ch,decoder_ch)
        self.head=nn.Sequential(DSConv(decoder_ch,decoder_ch),nn.Dropout2d(dropout),nn.Conv2d(decoder_ch,num_classes,1))
    def forward(self,x):
        size=x.shape[-2:]; h4=self.stem(x); h8=self.s8(h4); h16=self.s16(h8); h32=self.s32(h16)
        y=self.f4(h4,self.f8(h8,self.f16(h16,self.sppm(h32))))
        return F.interpolate(self.head(y),size=size,mode='bilinear',align_corners=False)

class STDCBlock(nn.Module):
    def __init__(self,in_ch:int,out_ch:int,stride:int=1,steps:int=4):
        super().__init__(); self.stride=stride; split=out_ch//2; rem=out_ch-split; parts=[split]
        for _ in range(steps-2): parts.append(max(8,rem//(steps-1)))
        parts.append(out_ch-sum(parts)); self.conv1=ConvBNAct(in_ch,parts[0],1)
        self.convs=nn.ModuleList(); prev=parts[0]
        for i in range(1,steps):
            self.convs.append(DSConv(prev,parts[i],3,stride if i==1 else 1)); prev=parts[i]
        self.down=nn.AvgPool2d(3,2,1) if stride==2 else nn.Identity(); self.project=ConvBNAct(sum(parts),out_ch,1)
    def forward(self,x):
        y=self.conv1(x); outs=[self.down(y) if self.stride==2 else y]; cur=y
        for conv in self.convs: cur=conv(cur); outs.append(cur)
        return self.project(torch.cat(outs,1))

class DetailAggregation(nn.Module):
    def __init__(self,c2,c4,out_ch):
        super().__init__(); self.p2=DSConv(c2,out_ch//2); self.p4=DSConv(c4,out_ch//2); self.out=DSConv(out_ch,out_ch)
    def forward(self,h2,h4): return self.out(torch.cat([F.avg_pool2d(self.p2(h2),2,2),self.p4(h4)],1))

class STDCFeatureFusion(nn.Module):
    def __init__(self,detail_ch,context_ch,out_ch):
        super().__init__(); self.d=ConvBNAct(detail_ch,out_ch,1); self.c=ConvBNAct(context_ch,out_ch,1); hid=max(8,out_ch//4)
        self.g=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(out_ch*2,hid,1),nn.ReLU(inplace=False),nn.Conv2d(hid,out_ch*2,1),nn.Sigmoid()); self.out=DSConv(out_ch,out_ch)
    def forward(self,d,c):
        d=self.d(d); c=_upsample(self.c(c),d); gd,gc=self.g(torch.cat([d,c],1)).chunk(2,1); return self.out(d*gd+c*gc)

class STDCSegAgri(nn.Module):
    def __init__(self,num_classes=3,input_channels=5,channels=(32,64,128,192),decoder_ch=96,dropout=0.03):
        super().__init__(); c2,c4,c8,c16=channels
        self.stem2=ConvBNAct(input_channels,c2,3,2); self.stem4=ConvBNAct(c2,c4,3,2); self.s8=STDCBlock(c4,c8,2); self.s16=STDCBlock(c8,c16,2)
        self.context=nn.Sequential(ResidualDSBlock(c16,dropout=dropout),ResidualDSBlock(c16,dropout=dropout)); self.detail=DetailAggregation(c2,c4,decoder_ch)
        self.cp=nn.Sequential(ConvBNAct(c16,decoder_ch,1),DSConv(decoder_ch,decoder_ch)); self.fuse=STDCFeatureFusion(decoder_ch,decoder_ch,decoder_ch)
        self.head=nn.Sequential(DSConv(decoder_ch,decoder_ch),nn.Dropout2d(dropout),nn.Conv2d(decoder_ch,num_classes,1))
    def forward(self,x):
        size=x.shape[-2:]; h2=self.stem2(x); h4=self.stem4(h2); h8=self.s8(h4); h16=self.context(self.s16(h8))
        return F.interpolate(self.head(self.fuse(self.detail(h2,h4),self.cp(h16))),size=size,mode='bilinear',align_corners=False)

class DAPPM(nn.Module):
    def __init__(self,in_ch,branch_ch,out_ch):
        super().__init__(); self.scales=nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s),ConvBNAct(in_ch,branch_ch,1)) for s in (1,2,4)])
        self.local=ConvBNAct(in_ch,branch_ch,1); self.process=nn.Sequential(DSConv(branch_ch*4,out_ch),ConvBNAct(out_ch,out_ch,1))
    def forward(self,x):
        outs=[self.local(x)]
        for s in self.scales: outs.append(F.interpolate(s(x),size=x.shape[-2:],mode='bilinear',align_corners=False))
        return self.process(torch.cat(outs,1))

class BilateralFusion(nn.Module):
    def __init__(self,high_ch,low_ch):
        super().__init__(); self.lh=ConvBNAct(low_ch,high_ch,1,act=False); self.hl=ConvBNAct(high_ch,low_ch,3,2,act=False); self.act=nn.ReLU(inplace=False)
    def forward(self,h,l):
        h=self.act(h+_upsample(self.lh(l),h)); l=self.act(l+self.hl(h)); return h,l

class DDRNetSlimAgri(nn.Module):
    def __init__(self,num_classes=3,input_channels=5,high_ch=32,low_ch=64,width_mult=1.0,dropout=0.03):
        super().__init__(); high_ch=_make_divisible(int(high_ch*width_mult),8); low_ch=_make_divisible(int(low_ch*width_mult),8)
        self.stem=nn.Sequential(ConvBNAct(input_channels,high_ch,3,2),ConvBNAct(high_ch,high_ch,3,2)); self.h1=ResidualDSBlock(high_ch,dropout=dropout)
        self.low_down=DSConv(high_ch,low_ch,3,2); self.l1=ResidualDSBlock(low_ch,dropout=dropout); self.f1=BilateralFusion(high_ch,low_ch); self.h2=ResidualDSBlock(high_ch,dropout=dropout)
        self.l2=nn.Sequential(DSConv(low_ch,low_ch,3,2),ResidualDSBlock(low_ch,dropout=dropout)); self.l16_l8=ConvBNAct(low_ch,low_ch,1); self.h_l8=DSConv(high_ch,low_ch,3,2)
        self.context=DAPPM(low_ch,max(16,low_ch//4),low_ch); self.lh=ConvBNAct(low_ch,high_ch,1); self.refine=nn.Sequential(ResidualDSBlock(high_ch,dropout=dropout),DSConv(high_ch,high_ch)); self.head=nn.Conv2d(high_ch,num_classes,1)
    def forward(self,x):
        size=x.shape[-2:]; h=self.h1(self.stem(x)); l=self.l1(self.low_down(h)); h,l=self.f1(h,l); h=self.h2(h); l16=self.l2(l); l8=l+_upsample(self.l16_l8(l16),l)+self.h_l8(h)
        h=h+_upsample(self.lh(self.context(l8)),h); return F.interpolate(self.head(self.refine(h)),size=size,mode='bilinear',align_corners=False)

class GEBlock(nn.Module):
    def __init__(self,in_ch,out_ch,stride=1,expansion=4,dropout=0.0):
        super().__init__(); mid=_make_divisible(in_ch*expansion,8); self.conv=nn.Sequential(ConvBNAct(in_ch,mid,3,stride,groups=in_ch),ConvBNAct(mid,out_ch,1,act=False))
        self.short=nn.Identity() if (stride==1 and in_ch==out_ch) else ConvBNAct(in_ch,out_ch,1,stride,act=False); self.drop=nn.Dropout2d(dropout) if dropout>0 else nn.Identity(); self.act=nn.ReLU(inplace=False)
    def forward(self,x): return self.act(self.short(x)+self.drop(self.conv(x)))

class BiSeNetV2Agri(nn.Module):
    def __init__(self,num_classes=3,input_channels=5,detail_channels=(32,48,64),semantic_channels=(16,32,64,128),fusion_ch=96,dropout=0.03):
        super().__init__(); d2,d4,d8=detail_channels; s2,s4,s8,s16=semantic_channels
        self.detail=nn.Sequential(ConvBNAct(input_channels,d2,3,2),ConvBNAct(d2,d2,3),ConvBNAct(d2,d4,3,2),ConvBNAct(d4,d4,3),ConvBNAct(d4,d8,3,2),ConvBNAct(d8,d8,3),ConvBNAct(d8,d8,3))
        self.semantic=nn.Sequential(ConvBNAct(input_channels,s2,3,2),ConvBNAct(s2,s2,3),GEBlock(s2,s4,2,dropout=dropout),GEBlock(s4,s4,1,dropout=dropout),GEBlock(s4,s8,2,dropout=dropout),GEBlock(s8,s8,1,dropout=dropout),GEBlock(s8,s16,2,dropout=dropout),GEBlock(s16,s16,1,dropout=dropout),ConvBNAct(s16,s8,1))
        self.dp=ConvBNAct(d8,fusion_ch,1,act=False); self.sp=ConvBNAct(s8,fusion_ch,1,act=False); self.dg=nn.Sequential(DSConv(d8,fusion_ch),nn.Sigmoid()); self.sg=nn.Sequential(ConvBNAct(s8,fusion_ch,1),nn.Sigmoid())
        self.out=nn.Sequential(nn.ReLU(inplace=False),DSConv(fusion_ch,fusion_ch),nn.Dropout2d(dropout),nn.Conv2d(fusion_ch,num_classes,1))
    def forward(self,x):
        size=x.shape[-2:]; d=self.detail(x); s=self.semantic(x); su=_upsample(s,d); y=self.dp(d)*_upsample(self.sg(s),d)+self.sp(su)*self.dg(d); return F.interpolate(self.out(y),size=size,mode='bilinear',align_corners=False)
