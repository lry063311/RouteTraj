import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial import cKDTree
from einops import rearrange
from timm.models.vision_transformer import Mlp
from models.attention import VanillaAttention
from models.patchify import PatchEmbed1D, PatchEmbed2D
from models.pos_emb import get_2d_sincos_pos_embed, get_1d_sincos_pos_embed_from_grid
from models.WideAndDeep import WideAndDeep


# -----------------------------------------------------------------------------
# 创新点 3: 拓扑感知交叉注意力模块 (Topology-Aware Cross-Attention)
# -----------------------------------------------------------------------------
class TopologyCrossAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        # Q: 轨迹特征, K/V: 路网拓扑特征
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, traj_tokens, road_features):
        """
        Args:
            traj_tokens (Query): [Batch, Seq_Len, Dim]
            road_features (Key/Value): [Batch, Num_Roads, Dim]
        """
        # 🔥 如果路网被 Dropout (传入 None)，直接返回原特征 (即退化为纯 DiT)
        if road_features is None:
            return traj_tokens

        # Q-K-V 交互：轨迹 Token 动态查询相关的路网特征
        attn_output, _ = self.cross_attn(query=traj_tokens,
                                         key=road_features,
                                         value=road_features)
        # 残差连接 + LayerNorm
        return self.norm(traj_tokens + attn_output)


class LocalRouteFusion(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.gate = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, traj_tokens, cond_tokens, c):
        if cond_tokens is None:
            return traj_tokens

        aligned_route = torch.repeat_interleave(cond_tokens, 2, dim=1)
        if aligned_route.shape[1] != traj_tokens.shape[1]:
            aligned_route = F.interpolate(
                aligned_route.transpose(1, 2),
                size=traj_tokens.shape[1],
                mode="linear",
                align_corners=False
            ).transpose(1, 2)

        mixed = torch.cat(
            [traj_tokens, aligned_route, traj_tokens - aligned_route, traj_tokens * aligned_route],
            dim=-1
        )
        update = self.fuse(mixed)
        gate = torch.sigmoid(self.gate(c)).unsqueeze(1)
        return self.norm(traj_tokens + gate * update)


class LocalRoadCandidateAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, query_tokens, candidate_tokens, candidate_mask=None):
        if candidate_tokens is None:
            return query_tokens, None

        query = self.query_proj(query_tokens)
        key = self.key_proj(candidate_tokens)
        value = self.value_proj(candidate_tokens)
        logits = torch.einsum("bld,blkd->blk", query, key) / np.sqrt(query.shape[-1])
        if candidate_mask is not None:
            logits = logits.masked_fill(~candidate_mask, -1e4)
        weights = torch.softmax(logits, dim=-1)
        fused = torch.sum(weights.unsqueeze(-1) * value, dim=2)
        return self.norm(query_tokens + self.out_proj(fused)), logits


# -----------------------------------------------------------------------------
# 辅助模块: Timestep Embedding
# -----------------------------------------------------------------------------
class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


# -----------------------------------------------------------------------------
# DirectTraj Block: 融合了 Cross-Attention 的 DiT Block
# -----------------------------------------------------------------------------
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DirectTrajBlock(nn.Module):
    def __init__(
            self,
            hidden_size,
            num_heads,
            mlp_ratio=4.0,
    ):
        super().__init__()
        # 1. Self-Attention
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = VanillaAttention(hidden_size, num_heads, hidden_size // num_heads)

        # 2. [创新点] Cross-Attention
        self.cross_attn = TopologyCrossAttention(hidden_size, num_heads)
        self.route_fusion = LocalRouteFusion(hidden_size)

        # 3. FFN
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        # 4. adaLN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, road_features):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = self.cross_attn(x, road_features)
        x = self.route_fusion(x, road_features, c)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SequenceScalarHead(nn.Module):
    def __init__(self, hidden_size, out_dim=1, input_dim=None):
        super().__init__()
        in_dim = hidden_size if input_dim is None else input_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class GlobalScalarHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# 主模型: DirectTraj
# -----------------------------------------------------------------------------
class DirectTraj(nn.Module):
    def __init__(
            self,
            traj_length=200,
            coarse_points=25,
            hidden_size=256,
            depth=6,
            num_heads=4,
            mlp_ratio=4.0,
            cond_dim=256,
            lon_lat_embedding=True,
            use_road_geometry_context=True,
            use_coarse_road_anchor=True,
    ):
        super().__init__()
        self.out_channels = 1 if lon_lat_embedding else 2
        self.patch_size = 1
        self.traj_length = traj_length
        self.coarse_points = coarse_points
        self.lon_lat_embedding = lon_lat_embedding
        self.hidden_size = hidden_size
        self.use_road_geometry_context = bool(use_road_geometry_context)
        self.use_coarse_road_anchor = bool(use_coarse_road_anchor)

        # 1. 输入嵌入
        if self.lon_lat_embedding:
            self.x_embedder = PatchEmbed2D(embed_dim=hidden_size)
        else:
            self.x_embedder = PatchEmbed1D(embed_dim=hidden_size)

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = WideAndDeep(embedding_dim=hidden_size)
        self.motion_projector = nn.Conv1d(6, hidden_size, kernel_size=1)
        self.coord_type_embed = nn.Parameter(torch.zeros(1, 2, hidden_size))

        seq_len = 2 * traj_length if lon_lat_embedding else traj_length
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, hidden_size), requires_grad=False)

        # 2. 维度适配
        self.road_projector = nn.Linear(cond_dim, hidden_size)
        self.road_geometry_projector = nn.Sequential(
            nn.Linear(7, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.road_context_norm = nn.LayerNorm(hidden_size)

        # 3. 骨干网络
        self.blocks = nn.ModuleList([
            DirectTrajBlock(
                hidden_size,
                num_heads,
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth)
        ])

        # 4. 输出层
        self.output_bound = 5.0
        self.coarse_head = SequenceScalarHead(hidden_size, out_dim=2)
        self.coarse_residual_scale = self.output_bound
        # Anchor mode should learn a local residual in the anchor's tangent /
        # normal frame instead of unconstrained xy offsets. Keep the lateral
        # motion tighter than the along-route motion.
        self.coarse_anchor_tangent_scale_m = 8.0
        self.coarse_anchor_normal_scale_m = 2.0
        self.register_buffer("geo_lon_mean", torch.tensor(0.0), persistent=False)
        self.register_buffer("geo_lon_std", torch.tensor(1.0), persistent=False)
        self.register_buffer("geo_lat_mean", torch.tensor(0.0), persistent=False)
        self.register_buffer("geo_lat_std", torch.tensor(1.0), persistent=False)
        self.city_road_bank = None
        self.city_road_bank_xy = None
        self.city_road_kdtree = None
        self.shared_road_features = None

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            if isinstance(module, nn.Conv1d):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        pos_embed = None
        if self.lon_lat_embedding:
            pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], self.traj_length)
        else:
            pos_embed = get_1d_sincos_pos_embed_from_grid(self.pos_embed.shape[-1],
                                                          np.arange(self.traj_length, dtype=np.float32))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        if self.lon_lat_embedding:
            w_lon = self.x_embedder.proj_lon.weight.data
            nn.init.xavier_uniform_(w_lon.view([w_lon.shape[0], -1]))
            w_lat = self.x_embedder.proj_lat.weight.data
            nn.init.xavier_uniform_(w_lat.view([w_lat.shape[0], -1]))
        nn.init.normal_(self.coord_type_embed, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.coarse_head.net[-1].weight, 0)
        nn.init.constant_(self.coarse_head.net[-1].bias, 0)

    def unpatchify(self, x):
        x_lon, x_lat = x[:, 0::2, :], x[:, 1::2, :]
        trajs = torch.cat((x_lon, x_lat), dim=2)
        trajs = rearrange(trajs, 'B L C -> B C L').contiguous()
        return trajs

    def _build_motion_tokens(self, x):
        vel = torch.diff(x, dim=-1, prepend=x[..., :1])
        acc = torch.diff(vel, dim=-1, prepend=vel[..., :1])
        motion = torch.cat([x, vel, acc], dim=1)
        motion_tokens = self.motion_projector(motion).transpose(1, 2)
        motion_tokens = torch.stack(
            [motion_tokens + self.coord_type_embed[:, 0:1, :], motion_tokens + self.coord_type_embed[:, 1:2, :]],
            dim=2
        )
        return rearrange(motion_tokens, "b l h d -> b (l h) d")

    def configure_geometry_scaling(
        self,
        lon_mean,
        lon_std,
        lat_mean,
        lat_std,
    ):
        self.geo_lon_mean.fill_(float(lon_mean))
        self.geo_lon_std.fill_(float(lon_std))
        self.geo_lat_mean.fill_(float(lat_mean))
        self.geo_lat_std.fill_(float(lat_std))

    def set_city_road_bank(self, road_bank_segments, road_bank_center_xy, road_bank_kdtree):
        self.city_road_bank = road_bank_segments.detach().cpu() if torch.is_tensor(road_bank_segments) else road_bank_segments
        self.city_road_bank_xy = road_bank_center_xy.detach().cpu() if torch.is_tensor(road_bank_center_xy) else road_bank_center_xy
        self.city_road_kdtree = road_bank_kdtree

    def set_shared_road_features(self, road_features):
        self.shared_road_features = road_features

    @staticmethod
    def _broadcast_ref(ref_tensor, target_tensor):
        while ref_tensor.dim() < target_tensor.dim():
            ref_tensor = ref_tensor.unsqueeze(-1)
        return ref_tensor

    def _meter_xy_to_norm_points(self, points_xy, ref_lon_deg, ref_lat_deg):
        ref_lon_deg = self._broadcast_ref(ref_lon_deg, points_xy[..., 0])
        ref_lat_deg = self._broadcast_ref(ref_lat_deg, points_xy[..., 1])
        meter_per_lon = 111320.0 * torch.cos(torch.deg2rad(ref_lat_deg)).clamp_min(1e-6)
        lon_deg = points_xy[..., 0] / meter_per_lon + ref_lon_deg
        lat_deg = points_xy[..., 1] / 110540.0 + ref_lat_deg
        lon_norm = (lon_deg - self.geo_lon_mean) / self.geo_lon_std.clamp_min(1e-6)
        lat_norm = (lat_deg - self.geo_lat_mean) / self.geo_lat_std.clamp_min(1e-6)
        return torch.stack([lon_norm, lat_norm], dim=-1)

    def _to_meter_xy(self, points_norm, ref_lon_deg, ref_lat_deg):
        ref_lon_deg = self._broadcast_ref(ref_lon_deg, points_norm[..., 0])
        ref_lat_deg = self._broadcast_ref(ref_lat_deg, points_norm[..., 1])
        lon_deg = points_norm[..., 0] * self.geo_lon_std + self.geo_lon_mean
        lat_deg = points_norm[..., 1] * self.geo_lat_std + self.geo_lat_mean
        meter_per_lon = 111320.0 * torch.cos(torch.deg2rad(ref_lat_deg))
        x = (lon_deg - ref_lon_deg) * meter_per_lon
        y = (lat_deg - ref_lat_deg) * 110540.0
        return torch.stack([x, y], dim=-1)

    def _global_ref_lon_lat(self, batch_size, device, dtype):
        ref_lon_deg = self.geo_lon_mean.to(device=device, dtype=dtype).view(1, 1).expand(batch_size, 1)
        ref_lat_deg = self.geo_lat_mean.to(device=device, dtype=dtype).view(1, 1).expand(batch_size, 1)
        return ref_lon_deg, ref_lat_deg

    def _to_global_meter_xy(self, points_norm):
        ref_lon_deg, ref_lat_deg = self._global_ref_lon_lat(points_norm.shape[0], points_norm.device, points_norm.dtype)
        return self._to_meter_xy(points_norm, ref_lon_deg, ref_lat_deg)

    def _point_to_segment_distance(self, points_xy, seg_start_xy, seg_end_xy):
        seg_vec = seg_end_xy - seg_start_xy
        seg_len_sq = (seg_vec * seg_vec).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        point_vec = points_xy.unsqueeze(2) - seg_start_xy.unsqueeze(1)
        proj = ((point_vec * seg_vec.unsqueeze(1)).sum(dim=-1, keepdim=True) / seg_len_sq.unsqueeze(1)).clamp(0.0, 1.0)
        closest = seg_start_xy.unsqueeze(1) + proj * seg_vec.unsqueeze(1)
        return torch.norm(points_xy.unsqueeze(2) - closest, dim=-1)

    def _reduce_pair_tokens(self, tokens):
        if not self.lon_lat_embedding:
            return tokens
        return rearrange(tokens, "b (l h) d -> b l h d", h=2).mean(dim=2)

    def _resample_sequence(self, sequence, target_len):
        if sequence.shape[1] == target_len:
            return sequence
        return F.interpolate(
            sequence.transpose(1, 2),
            size=target_len,
            mode="linear",
            align_corners=True
        ).transpose(1, 2).contiguous()

    def _upsample_traj(self, traj, target_len):
        if traj.shape[-1] == target_len:
            return traj
        return F.interpolate(
            traj,
            size=target_len,
            mode="linear",
            align_corners=True
        ).contiguous()

    def _build_coarse_anchor(self, road_segments):
        if road_segments is None or not self.use_coarse_road_anchor:
            return None
        seg_start = road_segments[..., 0:2]
        seg_end = road_segments[..., 2:4]
        road_polyline = torch.cat([seg_start[:, :1, :], seg_end], dim=1)
        coarse_anchor = self._resample_sequence(road_polyline, self.coarse_points)
        return coarse_anchor.transpose(1, 2).contiguous()

    def _build_anchor_tangent_normal(self, anchor_xy):
        if anchor_xy.shape[1] <= 1:
            tangent = torch.zeros_like(anchor_xy)
            tangent[..., 0] = 1.0
            normal = torch.zeros_like(anchor_xy)
            normal[..., 1] = 1.0
            return tangent, normal

        forward = torch.zeros_like(anchor_xy)
        forward[:, 1:-1, :] = 0.5 * (anchor_xy[:, 2:, :] - anchor_xy[:, :-2, :])
        forward[:, 0, :] = anchor_xy[:, 1, :] - anchor_xy[:, 0, :]
        forward[:, -1, :] = anchor_xy[:, -1, :] - anchor_xy[:, -2, :]
        tangent = forward / torch.norm(forward, dim=-1, keepdim=True).clamp_min(1e-6)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        return tangent, normal

    def _decode_coarse_skeleton(self, reduced_tokens, road_segments=None):
        coarse_tokens = torch.nan_to_num(
            self._resample_sequence(reduced_tokens, self.coarse_points),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        coarse_anchor = self._build_coarse_anchor(road_segments)
        raw_delta = torch.nan_to_num(
            torch.tanh(self.coarse_head(coarse_tokens.float())).float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        if coarse_anchor is None:
            coarse_delta = raw_delta.transpose(1, 2).contiguous() * self.coarse_residual_scale
            coarse_x0 = coarse_delta
        else:
            coarse_anchor = coarse_anchor.float()
            ref_lon_deg, ref_lat_deg = self._global_ref_lon_lat(
                coarse_anchor.shape[0],
                coarse_anchor.device,
                coarse_anchor.dtype,
            )
            anchor_points = coarse_anchor.transpose(1, 2).contiguous()
            anchor_xy = self._to_meter_xy(anchor_points, ref_lon_deg, ref_lat_deg)
            # Predict residual in the anchor's tangent / normal frame to keep
            # Stage 1 attached to the road polyline while still allowing local
            # correction along the route.
            tangent, normal = self._build_anchor_tangent_normal(anchor_xy)
            delta_t = raw_delta[..., 0] * self.coarse_anchor_tangent_scale_m
            delta_n = raw_delta[..., 1] * self.coarse_anchor_normal_scale_m
            delta_xy = delta_t.unsqueeze(-1) * tangent + delta_n.unsqueeze(-1) * normal
            coarse_xy = anchor_xy + delta_xy
            coarse_x0 = self._meter_xy_to_norm_points(coarse_xy, ref_lon_deg, ref_lat_deg).transpose(1, 2).contiguous()
        coarse_x0 = torch.nan_to_num(
            coarse_x0,
            nan=0.0,
            posinf=self.output_bound,
            neginf=-self.output_bound,
        ).clamp(-self.output_bound, self.output_bound)
        return coarse_x0

    def _encode_road_geometry(self, road_segments):
        if road_segments is None or not self.use_road_geometry_context:
            return None

        start = road_segments[..., 0:2]
        end = road_segments[..., 2:4]
        center = 0.5 * (start + end)
        delta = end - start
        length = torch.norm(delta, dim=-1, keepdim=True)
        direction = delta / (length + 1e-6)
        geom = torch.cat([center, delta, length, direction], dim=-1)
        return self.road_geometry_projector(geom)

    def _build_road_context(self, road_features, road_segments):
        context = None
        if road_features is not None:
            context = self.road_projector(road_features)

        road_geom = self._encode_road_geometry(road_segments)
        if context is None:
            context = road_geom
        elif road_geom is not None:
            context = context + road_geom

        if context is not None:
            context = torch.nan_to_num(self.road_context_norm(context), nan=0.0, posinf=0.0, neginf=0.0)
        return context

    def forward(self, x, t, y, road_features=None, road_segments=None, return_aux=False):
        """
        Args:
            x: [B, 2, L] 含噪轨迹
            t: [B] 时间步
            y: [B, ...] 属性
            road_features: [B, N, D] 路网特征 (可能为 None)
        """
        x = torch.nan_to_num(x, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-5.0, 5.0)
        if road_features is None and self.shared_road_features is not None:
            road_features = self.shared_road_features.expand(x.shape[0], -1, -1)
        x_embed = self.x_embedder(x)
        motion_tokens = self._build_motion_tokens(x)
        x = x_embed + self.pos_embed + motion_tokens
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y, cond_drop_prob=0.0)
        c = t_emb + y_emb

        road_context = self._build_road_context(road_features, road_segments)

        for block in self.blocks:
            x = block(x, c, road_context)
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        reduced_tokens = torch.nan_to_num(self._reduce_pair_tokens(x), nan=0.0, posinf=0.0, neginf=0.0)
        coarse_x0 = self._decode_coarse_skeleton(reduced_tokens, road_segments=road_segments)
        coarse_up_x0 = self._upsample_traj(coarse_x0, self.traj_length)

        if not return_aux:
            return coarse_up_x0

        return coarse_up_x0, {
            "coarse_x0": coarse_x0,
            "coarse_up_x0": coarse_up_x0,
            "raw_coarse_x0": coarse_x0,
        }
