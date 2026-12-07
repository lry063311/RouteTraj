from pathlib import Path
import json,hashlib
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset
from .contracts import Conditions

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
class PortoDataset(Dataset):
    def __init__(self,root,split,mode='main',cache=None,mae_hash=None):
        self.root=Path(root);self.manifest=read(self.root/'manifest.json');self.stats=read(self.root/'normalization.json');self.split=split;self.mode=mode
        name='train' if split=='train' else 'val_control' if mode=='known_route_control' else 'val_main'
        if split=='test':raise ValueError('Formal test is sealed in this release')
        self.parts=[];self.offsets=[0];self.part_ids=[];self.loaded=OrderedDict()
        for descriptor in self.manifest['splits'][name]['files']:
            path=self.root/descriptor['path']
            if path.is_dir():
                if sha(path/'arrays_manifest.json')!=descriptor['sha256']:raise ValueError('Shard identity changed')
                meta=read(path/'arrays_manifest.json')
                for q in meta['arrays']:
                    if sha(path/q['file'])!=q['sha256']:raise ValueError('Array identity changed')
                # IDs are small and retained for every shard. Ordinary reads close
                # their files immediately; retaining mmap views exhausts RLIMIT_NOFILE.
                z=dict(meta['metadata']);ids=np.load(path/'sample_ids.npy',allow_pickle=False);keys={q['key'] for q in meta['arrays']}|set(z)
            else:
                if sha(path)!=descriptor['sha256']:raise ValueError('Dataset shard identity changed')
                with np.load(path) as f:z={k:f[k] for k in ['normalization_sha256','split','mode','reference_source']};ids=f['sample_ids'];keys=set(f.files)
            if str(z['normalization_sha256'])!=sha(self.root/'normalization.json'):raise ValueError('Normalization identity mismatch')
            if str(z['split'])!=split or str(z['mode'])!=mode:raise ValueError('Wrong data role')
            if mode=='main' and split!='train' and any(k in keys for k in ['x0_sd','x0_xy','loss_mask','observed_xy']):raise ValueError('Targets in main inference pack')
            self.parts.append(path);self.part_ids.append(np.asarray(ids));self.offsets.append(self.offsets[-1]+len(ids))
        self.cache=None;self.cache_identity=None
        if cache is not None:
            cache=Path(cache);metadata=read(cache/f'{name}.json')
            if metadata['data_manifest_sha256']!=sha(self.root/'manifest.json') or metadata['mae_sha256']!=mae_hash:raise ValueError('Stale MAE feature cache')
            if metadata['split']!=split or metadata['mode']!=mode:raise ValueError('Wrong cache role')
            expected_ids=np.concatenate(self.part_ids).tolist()
            if metadata['sample_ids']!=expected_ids or sha(cache/metadata['array_file'])!=metadata['array_sha256']:raise ValueError('Cache contents changed')
            self.cache=np.load(cache/metadata['array_file'],mmap_mode='r');self.cache_identity=mae_hash
            if self.cache.shape!=(len(self),41,128):raise ValueError('MAE cache shape mismatch')
        if len(self)!=self.manifest['splits'][name]['available']:raise ValueError('Row-count mismatch')
    def __len__(self):return self.offsets[-1]
    def load_part(self,part):
        if part not in self.loaded:
            path=self.parts[part]
            if path.is_dir():
                meta=read(path/'arrays_manifest.json');z=dict(meta['metadata']);z.update({q['key']:np.load(path/q['file'],mmap_mode='r') for q in meta['arrays']})
            else:
                with np.load(path) as f:z={k:f[k] for k in f.files}
            self.loaded[part]=z
            while len(self.loaded)>4:self.loaded.popitem(last=False)
        self.loaded.move_to_end(part);return self.loaded[part]
    def __getitem__(self,i):
        if not 0<=i<len(self):raise IndexError(i)
        part=int(np.searchsorted(self.offsets,i,side='right')-1);j=i-self.offsets[part];z=self.load_part(part);a,b=z['route_offsets'][j:j+2]
        return dict(attributes=np.array(z['attributes'][j]),road_segments=np.array(z['road_segments'][j]),od_xy=np.array(z['od_xy'][j]),route=np.array(z['route_points'][a:b]),sample_id=int(z['sample_ids'][j]),split=self.split,mode=self.mode,reference_source=str(z['reference_source']),mae_features=np.asarray(self.cache[i]) if self.cache is not None else None,mae_identity=self.cache_identity,x0_sd=np.array(z['x0_sd'][j]) if 'x0_sd' in z else None,x0_xy=np.array(z['x0_xy'][j]) if 'x0_xy' in z else None,loss_mask=np.array(z['loss_mask'][j]) if 'loss_mask' in z else None,observed_xy=np.array(z['observed_xy'][j]) if 'observed_xy' in z else None)
def collate(rows):
    r=rows[0]
    if any((q['split'],q['mode'],q['reference_source'])!=(r['split'],r['mode'],r['reference_source']) for q in rows):raise ValueError('Mixed protocols')
    def tensor(key):return torch.from_numpy(np.stack([q[key] for q in rows])) if r[key] is not None else None
    c=Conditions(tensor('attributes'),tensor('road_segments'),tensor('od_xy'),[q['route'] for q in rows],torch.tensor([q['sample_id'] for q in rows]),r['split'],r['mode'],r['reference_source'],tensor('mae_features'),r['mae_identity']);c.validate()
    return dict(condition=c,x0_sd=tensor('x0_sd'),x0_xy=tensor('x0_xy'),loss_mask=tensor('loss_mask'),observed_xy=tensor('observed_xy'))
