from argparse import Namespace
from contextlib import contextmanager
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn
from einops import rearrange
from timm.models.resnet import Bottleneck

from model import MODEL, get_model
from model.mvad import MID_LAYER, MVAD, mvad
from model.mvrec_plugin import MVREC_MVAS, ReferenceBank


def _cfg_get(cfg: Optional[Any], key: str, default: Any) -> Any:
	if cfg is None:
		return default
	if isinstance(cfg, dict):
		return cfg.get(key, default)
	return getattr(cfg, key, default)


def _cfg_with_overrides(cfg: Optional[Any], **overrides) -> Optional[Any]:
	if cfg is None:
		return None
	if isinstance(cfg, dict):
		out = dict(cfg)
		out.update(overrides)
		return out
	values = dict(vars(cfg)) if hasattr(cfg, "__dict__") else {}
	values.update(overrides)
	return Namespace(**values)


@contextmanager
def _preserve_torch_rng():
	cpu_state = torch.random.get_rng_state()
	cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
	try:
		yield
	finally:
		torch.random.set_rng_state(cpu_state)
		if cuda_states is not None:
			torch.cuda.set_rng_state_all(cuda_states)


class MVREC_MID_LAYER(MID_LAYER):
	"""MID_LAYER with only MVAS evidence selection replaced by MV-REC."""

	def __init__(
		self,
		block,
		layers,
		width_per_group=64,
		windows=[8, 8, 8],
		topks=[16, 32, 64],
		norm_layer=None,
		use_mvrec=True,
		mvrec_ref_path=None,
		mvrec_class_aware=False,
		mvrec=None,
	):
		super().__init__(
			block=block,
			layers=layers,
			width_per_group=width_per_group,
			windows=windows,
			topks=topks,
			norm_layer=norm_layer,
		)
		self.use_mvrec = use_mvrec
		self.mvrec_cfg = mvrec
		self.mvrec_ref_path = mvrec_ref_path
		self.mvrec_class_aware = mvrec_class_aware
		self.last_mvrec_diag: Dict[str, Dict[str, torch.Tensor]] = {}

		if not self.use_mvrec:
			return

		ref_bank = ReferenceBank(
			ref_path=mvrec_ref_path,
			class_aware=mvrec_class_aware,
			no_reference_mode=bool(_cfg_get(mvrec, "no_reference_mode", False)),
		)
		repeated_mvrec = mvrec
		if not bool(_cfg_get(mvrec, "use_query_veil_repeated", True)):
			repeated_mvrec = _cfg_with_overrides(mvrec, use_query_veil=False, use_random_mask=False)
		with _preserve_torch_rng():
			self.mvas0 = MVREC_MVAS(
				d_model=64,
				n_win=windows[0],
				num_heads=8,
				topk=topks[0],
				scale_id=0,
				ref_bank=ref_bank,
				mvrec_cfg=mvrec,
			)
			self.mvas1 = MVREC_MVAS(
				d_model=128,
				n_win=windows[1],
				num_heads=8,
				topk=topks[1],
				scale_id=1,
				ref_bank=ref_bank,
				mvrec_cfg=mvrec,
			)
			self.mvas11 = MVREC_MVAS(
				d_model=128,
				n_win=windows[1],
				num_heads=8,
				topk=topks[1],
				scale_id=1,
				ref_bank=ref_bank,
				mvrec_cfg=repeated_mvrec,
			)
			self.mvas2 = MVREC_MVAS(
				d_model=256,
				n_win=windows[2],
				num_heads=8,
				topk=topks[2],
				scale_id=2,
				ref_bank=ref_bank,
				mvrec_cfg=mvrec,
			)
			self.mvas21 = MVREC_MVAS(
				d_model=256,
				n_win=windows[2],
				num_heads=8,
				topk=topks[2],
				scale_id=2,
				ref_bank=ref_bank,
				mvrec_cfg=repeated_mvrec,
			)
			self.mvas22 = MVREC_MVAS(
				d_model=256,
				n_win=windows[2],
				num_heads=8,
				topk=topks[2],
				scale_id=2,
				ref_bank=ref_bank,
				mvrec_cfg=repeated_mvrec,
			)
			self.mvas23 = MVREC_MVAS(
				d_model=256,
				n_win=windows[2],
				num_heads=8,
				topk=topks[2],
				scale_id=2,
				ref_bank=ref_bank,
				mvrec_cfg=repeated_mvrec,
			)

	def set_collect_diagnostics(self, enabled=True):
		for module in [self.mvas0, self.mvas1, self.mvas11, self.mvas2, self.mvas21, self.mvas22, self.mvas23]:
			if hasattr(module, "set_collect_diagnostics"):
				module.set_collect_diagnostics(enabled)

	def _mvas(
		self,
		name: str,
		module: nn.Module,
		cv_feature: torch.Tensor,
		mv_feature: torch.Tensor,
		pos_embed: torch.Tensor,
		scale_id: int,
		view_id: int,
		support_view_ids: Sequence[int],
		cls_id=None,
	) -> torch.Tensor:
		if not self.use_mvrec:
			return module(cv_feature + pos_embed, mv_feature)
		ctx = module(
			cv_feature=cv_feature,
			mv_feature=mv_feature,
			pos_embed=pos_embed,
			scale_id=scale_id,
			view_id=view_id,
			support_view_ids=support_view_ids,
			cls_id=cls_id,
		)
		if getattr(module, "last_diag", None):
			self.last_mvrec_diag[name] = module.last_diag
		return ctx

	def forward(self, input, cls_id=None):
		if not self.use_mvrec:
			return super().forward(input)

		self.last_mvrec_diag = {}

		# layer 0
		mid_feature0 = rearrange(input[0], "(b f) c h w-> b f h w c", f=5).contiguous()
		sv_features = []
		for i in range(mid_feature0.size(1)):
			cv_feature = mid_feature0[:, i, :]
			pos_embed = self.pos_embed0(cv_feature)
			pos_embed = rearrange(pos_embed, "(h w) c -> h w c", h=64, w=64).contiguous()
			pos_embed = torch.cat([pos_embed.unsqueeze(0)] * cv_feature.size(0), dim=0)
			mv_feature = torch.cat([mid_feature0[:, :i], mid_feature0[:, i + 1:]], dim=1)
			support_view_ids = [j for j in range(5) if j != i]
			ctx = self._mvas("mvas0", self.mvas0, cv_feature, mv_feature, pos_embed, 0, i, support_view_ids, cls_id)
			x = self.norm01(cv_feature + self.drop_path(ctx))
			fused_cv_feat = self.norm02(x + self.mlp0(x))
			sv_features.append(fused_cv_feat.unsqueeze(dim=1))
		enhance_sv_features = torch.cat(sv_features, dim=1)
		enhance_sv_features = rearrange(enhance_sv_features, "b f h w c -> (b f) c h w").contiguous()
		fpn0 = self.relu(self.bn1(self.conv1(enhance_sv_features)))

		# layer 1
		mid_feature1 = rearrange(input[1], "(b f) c h w-> b f h w c", f=5).contiguous()
		sv_features = []
		for i in range(mid_feature1.size(1)):
			cv_feature = mid_feature1[:, i, :]
			pos_embed = self.pos_embed1(cv_feature)
			pos_embed = rearrange(pos_embed, "(h w) c -> h w c", h=32, w=32).contiguous()
			pos_embed = torch.cat([pos_embed.unsqueeze(0)] * cv_feature.size(0), dim=0)
			mv_feature = torch.cat([mid_feature1[:, :i], mid_feature1[:, i + 1:]], dim=1)
			support_view_ids = [j for j in range(5) if j != i]
			ctx = self._mvas("mvas1", self.mvas1, cv_feature, mv_feature, pos_embed, 1, i, support_view_ids, cls_id)
			x = self.norm11(cv_feature + self.drop_path(ctx))
			x = self.norm12(x + self.mlp1(x))
			ctx = self._mvas("mvas11", self.mvas11, x, mv_feature, pos_embed, 1, i, support_view_ids, cls_id)
			x = self.norm111(x + self.drop_path(ctx))
			fused_cv_feat = self.norm121(x + self.mlp11(x))
			sv_features.append(fused_cv_feat.unsqueeze(dim=1))
		enhance_sv_features = torch.cat(sv_features, dim=1)
		enhance_sv_features = rearrange(enhance_sv_features, "b f h w c -> (b f) c h w").contiguous()
		fpn1 = self.relu(self.bn21(self.conv21(enhance_sv_features))) + fpn0

		# layer 2
		mid_feature2 = rearrange(input[2], "(b f) c h w-> b f h w c", f=5).contiguous()
		sv_features = []
		for i in range(mid_feature2.size(1)):
			cv_feature = mid_feature2[:, i, :]
			pos_embed = self.pos_embed2(cv_feature)
			pos_embed = rearrange(pos_embed, "(h w) c -> h w c", h=16, w=16).contiguous()
			pos_embed = torch.cat([pos_embed.unsqueeze(0)] * cv_feature.size(0), dim=0)
			mv_feature = torch.cat([mid_feature2[:, :i], mid_feature2[:, i + 1:]], dim=1)
			support_view_ids = [j for j in range(5) if j != i]
			ctx = self._mvas("mvas2", self.mvas2, cv_feature, mv_feature, pos_embed, 2, i, support_view_ids, cls_id)
			x = self.norm21(cv_feature + self.drop_path(ctx))
			x = self.norm22(x + self.mlp2(x))
			ctx = self._mvas("mvas21", self.mvas21, x, mv_feature, pos_embed, 2, i, support_view_ids, cls_id)
			x = self.norm211(x + self.drop_path(ctx))
			x = self.norm221(x + self.mlp21(x))
			ctx = self._mvas("mvas22", self.mvas22, x, mv_feature, pos_embed, 2, i, support_view_ids, cls_id)
			x = self.norm212(x + self.drop_path(ctx))
			x = self.norm222(x + self.mlp22(x))
			ctx = self._mvas("mvas23", self.mvas23, x, mv_feature, pos_embed, 2, i, support_view_ids, cls_id)
			x = self.norm213(x + self.drop_path(ctx))
			fused_cv_feat = self.norm223(x + self.mlp23(x))
			sv_features.append(fused_cv_feat.unsqueeze(dim=1))
		enhance_sv_features = torch.cat(sv_features, dim=1)
		enhance_sv_features = rearrange(enhance_sv_features, "b f h w c -> (b f) c h w").contiguous()

		sv_features = self.relu(self.bn2(self.conv2(fpn1))) + self.relu(self.bn31(self.conv31(enhance_sv_features)))
		enhance_sv_features = self.relu(self.bnf(self.convf(sv_features)))
		output = self.bn_layer(enhance_sv_features)
		return output.contiguous()


class MVREC_MVAD(MVAD):
	def __init__(
		self,
		model_t,
		model_s,
		windows=[8, 8, 8],
		topks=[16, 32, 64],
		use_mvrec=True,
		mvrec_ref_path=None,
		mvrec_class_aware=False,
		mvrec=None,
	):
		super(MVAD, self).__init__()
		self.use_mvrec = use_mvrec
		self.net_t = get_model(model_t)
		self.mff_oce = MVREC_MID_LAYER(
			Bottleneck,
			3,
			windows=windows,
			topks=topks,
			use_mvrec=use_mvrec,
			mvrec_ref_path=mvrec_ref_path,
			mvrec_class_aware=mvrec_class_aware,
			mvrec=mvrec,
		)
		self.net_s = get_model(model_s)
		self.frozen_layers = ["net_t"]

	def set_collect_diagnostics(self, enabled=True):
		if hasattr(self.mff_oce, "set_collect_diagnostics"):
			self.mff_oce.set_collect_diagnostics(enabled)


@MODEL.register_module
def mvad_mvrec(pretrained=False, use_mvrec=True, **kwargs):
	"""Opt-in MV-REC variant.

	When ``use_mvrec=False`` this returns the original MVAD model, so the
	baseline behavior does not require references and remains untouched.
	"""
	if not use_mvrec:
		filtered = {k: v for k, v in kwargs.items() if k not in ("mvrec_ref_path", "mvrec_class_aware", "mvrec")}
		return mvad(pretrained=pretrained, **filtered)
	return MVREC_MVAD(windows=[14, 9, 6], topks=[4, 4, 4], use_mvrec=use_mvrec, **kwargs)
