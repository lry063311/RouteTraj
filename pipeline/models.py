from pathlib import Path
import sys,hashlib,math
import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import replace
from .contracts import require_conditions
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'native_anchor'))
from models.directtraj import DirectTraj
from native_control.geounet import UNetModel
from native_mae.road_encoder import MAE_ViT
MAE_SHA256='916f9efdf4b3cccd4c2fa766d0b1941056c6fb9451bbd49262a20be89eba66aa'

class FrozenRoadMAE(nn.Module):
    def __init__(self,weight=None):
        super().__init__();weight=Path(weight or ROOT/'weights/shared_road_mae.pt')
        if not weight.exists():raise FileNotFoundError('Shared pretrained MAE is required')
        self.identity=hashlib.sha256(weight.read_bytes()).hexdigest()
        if self.identity!=MAE_SHA256:raise ValueError('Shared MAE weight identity mismatch')
        m=MAE_ViT(image_size=200,patch_size=5,emb_dim=128,encoder_layer=8,encoder_head=4,decoder_layer=4,decoder_head=4,mask_ratio=0.)
        m.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);self.encoder=m.encoder
        self.requires_grad_(False);self.train(False)
    def train(self,mode=True):return super().train(False)
    @torch.no_grad()
    def forward(self,segments):
        # Exactly the same road coordinates and ordered raw output for both models.
        with torch.autocast(device_type=segments.device.type,enabled=False):
            x=segments[:,:,:2].transpose(1,2).float();e=self.encoder;p=e.patchify(x).permute(2,0,1)+e.pos_embedding;t=torch.cat([e.cls_token.expand(-1,len(x),-1),p],dim=0).permute(1,0,2)
            return e.layer_norm(e.transformer(t)).float() # [B, CLS+40,128]

class AnchorDenoiser(DirectTraj):
    def __init__(self):super().__init__(traj_length=200,coarse_points=64,hidden_size=128,depth=6,num_heads=4,cond_dim=128,use_road_geometry_context=True,use_coarse_road_anchor=True)
    def forward(self,x,t,attributes,raw_mae,road_segments):
        tokens=self.x_embedder(x)+self.pos_embed+self._build_motion_tokens(x)
        c=self.t_embedder(t)+self.y_embedder(attributes,cond_drop_prob=0.)
        # Preserve AnchorTraj's native CLS/local fusion and length alignment.
        road=raw_mae[:,1:]+raw_mae[:,:1];road=F.interpolate(road.transpose(1,2),size=200,mode='linear',align_corners=False).transpose(1,2)
        context=self._build_road_context(road,road_segments)
        for block in self.blocks:tokens=block(tokens,c,context)
        raw=self.coarse_head(self._resample_sequence(self._reduce_pair_tokens(tokens),64));increments=F.softplus(raw[:,1:,0])+1e-6;cumulative=torch.cumsum(increments,1);u=torch.cat([torch.zeros_like(cumulative[:,:1]),cumulative/cumulative[:,-1:]],1)
        coarse=torch.stack([2*u-1,raw[:,:,1]],1)
        return F.interpolate(coarse,size=200,mode='linear',align_corners=True)

def native_safe_attributes(attributes):
    # Native ControlTraj keeps its 288-way departure embedding and wide5 block.
    # OD4 + cyclic time -> departure category + OD4 + continuous day fraction.
    angle=torch.remainder(torch.atan2(attributes[:,4].double(),attributes[:,5].double()),2*math.pi);fraction=angle/(2*math.pi)
    category=torch.floor(fraction*288+1e-5).long().remainder(288)
    return torch.cat([category[:,None].to(attributes.dtype),attributes[:,:4],fraction[:,None].to(attributes.dtype)],1)

class ControlDenoiser(nn.Module):
    def __init__(self):
        super().__init__();self.unet=UNetModel(in_channels=2,out_channels=2,channels=64,n_res_blocks=2,attention_levels=[0,1,2],channel_multipliers=[1,2,2,2],n_heads=4,tf_layers=1,d_cond=128)
    def forward(self,x,t,attributes,raw_mae,road_segments):return self.unet(x,t,cond=raw_mae[:,1:],attr=native_safe_attributes(attributes))

class ExperimentModel(nn.Module):
    def __init__(self,kind,weight=None):
        super().__init__()
        if kind not in {'anchor','control'}:raise ValueError('Unknown model')
        self.kind=kind;self.mae=FrozenRoadMAE(weight);self.denoiser=AnchorDenoiser() if kind=='anchor' else ControlDenoiser()
    def encoded(self,c):
        require_conditions(c)
        if c.mae_features is not None:
            if c.mae_identity!=self.mae.identity or c.mae_features.shape!=(len(c.sample_ids),41,128):raise ValueError('Wrong MAE cache identity')
            return c
        return replace(c,mae_features=self.mae(c.road_segments),mae_identity=self.mae.identity)
    def forward(self,x,t,c):
        c=self.encoded(c)
        if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite diffusion input')
        out=self.denoiser(x,t,c.attributes,c.mae_features,c.road_segments)
        if out.shape!=x.shape or not torch.isfinite(out).all():raise FloatingPointError('Invalid denoiser output')
        return out
