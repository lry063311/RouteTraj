from dataclasses import dataclass,replace
import torch

@dataclass
class Conditions:
    attributes:torch.Tensor
    road_segments:torch.Tensor
    od_xy:torch.Tensor
    routes:list
    sample_ids:torch.Tensor
    split:str
    mode:str
    reference_source:str
    mae_features:torch.Tensor|None=None
    mae_identity:str|None=None
    def validate(self):
        if self.split not in {'train','val','test'} or self.mode not in {'main','known_route_control'}:raise ValueError('Undeclared data protocol')
        if self.split!='train' and self.mode=='main' and self.reference_source!='OD_OSM_planner':raise ValueError('Main inference rejects target-matched references')
        if self.reference_source not in {'OD_OSM_planner','target_matched_OSM'}:raise ValueError('Unknown reference source')
        if self.attributes.shape!=(len(self.sample_ids),6):raise ValueError('Exactly OD4 and departure sin/cos required')
        if self.road_segments.shape!=(len(self.sample_ids),200,4):raise ValueError('200 route segments required')
        if not torch.isfinite(self.attributes).all() or not torch.isfinite(self.road_segments).all():raise ValueError('Nonfinite conditions')
        circle=self.attributes[:,4:].float().square().sum(1)
        if not torch.all((circle>.99)&(circle<1.01)):raise ValueError('Departure sin/cos schema mismatch')
    def to(self,device):
        return replace(self,attributes=self.attributes.to(device),road_segments=self.road_segments.to(device),od_xy=self.od_xy.to(device),mae_features=self.mae_features.to(device) if self.mae_features is not None else None)

def require_conditions(value):
    if not isinstance(value,Conditions):raise TypeError('Pass a Conditions object, never a labelled training batch')
    value.validate()
