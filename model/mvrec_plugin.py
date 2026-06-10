import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


def _as_bool(value: Any, default: bool = False) -> bool:
	if value is None:
		return default
	if isinstance(value, bool):
		return value
	if isinstance(value, str):
		return value.lower() in ("1", "true", "yes", "y", "on")
	return bool(value)


def _cfg_get(cfg: Optional[Union[Dict[str, Any], Any]], key: str, default: Any) -> Any:
	if cfg is None:
		return default
	if isinstance(cfg, dict):
		return cfg.get(key, default)
	return getattr(cfg, key, default)


def _identity_linear(linear: nn.Linear) -> None:
	nn.init.zeros_(linear.bias)
	nn.init.zeros_(linear.weight)
	rows, cols = linear.weight.shape
	with torch.no_grad():
		linear.weight[: min(rows, cols), : min(rows, cols)] = torch.eye(min(rows, cols))


def _normalize_ref_dict(ref_obj: Dict[Any, Any]) -> Dict[Any, Tensor]:
	out = {}
	for key, value in ref_obj.items():
		scale_id = int(key) if isinstance(key, str) and key.isdigit() else key
		out[scale_id] = value.float()
	return out


class ReferenceBank(nn.Module):
	"""Frozen normal reference descriptors for view-window calibration.

	Expected global reference format:
	``{0: [5, 196, 64], 1: [5, 81, 128], 2: [5, 36, 256]}``.
	A wrapper key such as ``{"refs": ...}`` is also accepted.
	"""

	expected_shapes = {
		0: (5, 196, 64),
		1: (5, 81, 128),
		2: (5, 36, 256),
	}

	def __init__(
		self,
		ref_path: Optional[str] = None,
		class_aware: bool = False,
		no_reference_mode: bool = False,
	):
		super().__init__()
		self.ref_path = ref_path
		self.class_aware = class_aware
		self.no_reference_mode = no_reference_mode
		self.class_refs: Optional[Dict[Any, Dict[Any, Tensor]]] = None

		if no_reference_mode:
			self._register_zero_refs()
			return
		if not ref_path:
			raise FileNotFoundError(
				"MV-REC requires mvrec_ref_path when use_mvrec=True. "
				"Run tools/precompute_mvrec_ref.py first, or set no_reference_mode=True for debug only."
			)
		if not os.path.exists(ref_path):
			raise FileNotFoundError(
				f"MV-REC reference bank not found: {ref_path}. "
				"Run tools/precompute_mvrec_ref.py to create ref_bank.pt."
			)
		ref_obj = torch.load(ref_path, map_location="cpu")
		self._load_ref_obj(ref_obj)

	def _register_zero_refs(self) -> None:
		for scale_id, shape in self.expected_shapes.items():
			self.register_buffer(f"ref_scale_{scale_id}", torch.zeros(shape), persistent=False)

	def _load_ref_obj(self, ref_obj: Any) -> None:
		if isinstance(ref_obj, dict) and "refs" in ref_obj:
			ref_obj = ref_obj["refs"]
		if isinstance(ref_obj, dict) and "global" in ref_obj:
			ref_obj = ref_obj["global"]

		if self.class_aware:
			self.class_refs = {}
			for cls_id, cls_refs in ref_obj.items():
				if isinstance(cls_refs, dict) and "refs" in cls_refs:
					cls_refs = cls_refs["refs"]
				self.class_refs[cls_id] = _normalize_ref_dict(cls_refs)
			global_ref = next(iter(self.class_refs.values()))
		else:
			global_ref = _normalize_ref_dict(ref_obj)

		for scale_id in (0, 1, 2):
			if scale_id not in global_ref:
				raise KeyError(f"Reference bank missing scale {scale_id}. Available keys: {list(global_ref.keys())}")
			ref = global_ref[scale_id].float()
			self._validate_ref(scale_id, ref)
			self.register_buffer(f"ref_scale_{scale_id}", ref, persistent=False)

	def _validate_ref(self, scale_id: int, ref: Tensor) -> None:
		expected = self.expected_shapes.get(scale_id)
		if expected is None:
			return
		if tuple(ref.shape) != expected:
			raise ValueError(f"Reference scale {scale_id} shape {tuple(ref.shape)} != expected {expected}")

	def _global_ref(self, scale_id: int) -> Tensor:
		ref = getattr(self, f"ref_scale_{scale_id}", None)
		if ref is None:
			raise KeyError(f"Reference bank missing scale {scale_id}")
		return ref

	def _class_ref(self, scale_id: int, cls_id: Any, device: torch.device) -> Tensor:
		if not self.class_aware or self.class_refs is None or cls_id is None:
			return self._global_ref(scale_id)
		if isinstance(cls_id, (list, tuple)):
			raise TypeError("_class_ref expects one class id, got a sequence")
		if cls_id not in self.class_refs:
			return self._global_ref(scale_id)
		ref = self.class_refs[cls_id][scale_id]
		return ref.to(device=device)

	def get_target(
		self,
		scale_id: int,
		view_id: int,
		batch_size: int,
		device: torch.device,
		cls_id: Optional[Union[Any, Sequence[Any]]] = None,
	) -> Tensor:
		if self.class_aware and isinstance(cls_id, (list, tuple)):
			refs = [self._class_ref(scale_id, cid, device)[view_id] for cid in cls_id]
			return torch.stack(refs, dim=0).to(device=device)
		ref = self._class_ref(scale_id, cls_id, device) if self.class_aware else self._global_ref(scale_id)
		ref = ref.to(device=device)
		return ref[view_id].unsqueeze(0).expand(batch_size, -1, -1).contiguous()

	def get_support(
		self,
		scale_id: int,
		support_view_ids: Sequence[int],
		batch_size: int,
		device: torch.device,
		cls_id: Optional[Union[Any, Sequence[Any]]] = None,
	) -> Tensor:
		view_ids = torch.as_tensor(list(support_view_ids), dtype=torch.long)
		if self.class_aware and isinstance(cls_id, (list, tuple)):
			refs = []
			for cid in cls_id:
				ref = self._class_ref(scale_id, cid, device)
				refs.append(ref.index_select(0, view_ids.to(ref.device)).flatten(0, 1))
			return torch.stack(refs, dim=0).to(device=device)
		ref = self._class_ref(scale_id, cls_id, device) if self.class_aware else self._global_ref(scale_id)
		ref = ref.to(device=device)
		return ref.index_select(0, view_ids.to(device)).flatten(0, 1).unsqueeze(0).expand(batch_size, -1, -1).contiguous()


class QueryVeil(nn.Module):
	"""Adaptive soft replacement of suspicious query descriptors by normal references."""

	def __init__(
		self,
		d_model: int,
		gamma: float = 10.0,
		veil_tau: float = 0.3,
		random_mask_ratio: float = 0.1,
		query_mask_cap: float = 1.0,
		use_query_veil: bool = True,
		use_random_mask: bool = True,
	):
		super().__init__()
		self.gamma = gamma
		self.veil_tau = veil_tau
		self.random_mask_ratio = random_mask_ratio
		self.query_mask_cap = max(0.0, min(float(query_mask_cap), 1.0))
		self.use_query_veil = use_query_veil
		self.use_random_mask = use_random_mask
		self.norm = nn.LayerNorm(d_model, eps=1e-6)
		self.q_proj = nn.Linear(d_model, d_model)
		_identity_linear(self.q_proj)

	def forward(
		self,
		target_desc: Tensor,
		target_ref: Tensor,
		pos_win: Optional[Tensor] = None,
		view_embed: Optional[Tensor] = None,
	) -> Tuple[Tensor, Dict[str, Tensor]]:
		desc_n = F.normalize(target_desc, dim=-1)
		ref_n = F.normalize(target_ref, dim=-1)
		target_dev = (1.0 - (desc_n * ref_n).sum(dim=-1, keepdim=True)).clamp_min(0.0)

		if self.use_query_veil:
			adaptive_mask = torch.sigmoid(self.gamma * (target_dev.detach() - self.veil_tau))
			if self.training and self.use_random_mask and self.random_mask_ratio > 0:
				rand_mask = (torch.rand_like(adaptive_mask) < self.random_mask_ratio).to(adaptive_mask.dtype)
				query_mask = torch.maximum(adaptive_mask, rand_mask)
			else:
				query_mask = adaptive_mask
			if self.query_mask_cap < 1.0:
				query_mask = query_mask.clamp(max=self.query_mask_cap)
			z = (1.0 - query_mask) * self.norm(target_desc) + query_mask * self.norm(target_ref)
			if pos_win is not None:
				z = z + pos_win
			if view_embed is not None:
				z = z + view_embed
			q_veiled = self.q_proj(z)
		else:
			adaptive_mask = torch.zeros_like(target_dev)
			query_mask = adaptive_mask
			q_veiled = target_desc
			if pos_win is not None:
				q_veiled = q_veiled + pos_win
			if view_embed is not None:
				q_veiled = q_veiled + view_embed

		diag = {
			"target_dev": target_dev,
			"adaptive_mask": adaptive_mask,
			"query_mask": query_mask,
		}
		return q_veiled, diag


class LoadReferenceCalibration(nn.Module):
	"""Load-reference support-side evidence calibration."""

	def __init__(
		self,
		lambda_lrc: float = 0.5,
		rho: float = 1.5,
		temperature: float = 1.0,
		detach_calibration: bool = True,
		use_lrc: bool = True,
		use_load: bool = True,
		use_reference_deviation: bool = True,
	):
		super().__init__()
		self.lambda_lrc = lambda_lrc
		self.rho = rho
		self.temperature = temperature
		self.detach_calibration = detach_calibration
		self.use_lrc = use_lrc
		self.use_load = use_load
		self.use_reference_deviation = use_reference_deviation

	def forward(self, score_raw: Tensor, support_desc: Tensor, support_ref: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
		temp = max(float(self.temperature), 1e-6)
		a = torch.softmax(score_raw / temp, dim=-1)
		load = a.sum(dim=1)
		load_mean = load.mean(dim=-1, keepdim=True).clamp_min(1e-6)

		if self.use_load:
			overuse = F.relu(load / load_mean - self.rho)
		else:
			overuse = torch.ones_like(load)

		support_dev_value = (
			1.0
			- (F.normalize(support_desc, dim=-1) * F.normalize(support_ref, dim=-1)).sum(dim=-1)
		).clamp_min(0.0)
		if self.use_reference_deviation:
			support_dev = support_dev_value
		else:
			support_dev = torch.ones_like(support_dev_value)

		if self.use_lrc:
			penalty = overuse * support_dev
			if self.detach_calibration:
				penalty = penalty.detach()
			score_calibrated = score_raw - self.lambda_lrc * penalty.unsqueeze(1)
		else:
			score_calibrated = score_raw

		diag = {
			"load": load,
			"overuse": overuse if self.use_load else torch.zeros_like(load),
			"support_dev": support_dev_value,
			"score_raw": score_raw,
			"score_calibrated": score_calibrated,
		}
		return score_calibrated, diag


class MVRECSelector(nn.Module):
	"""Window selector that replaces raw-correlation TopK with calibrated evidence TopK."""

	def __init__(
		self,
		qk_dim: int,
		topk: int = 4,
		qk_scale: Optional[float] = None,
		lrc: Optional[LoadReferenceCalibration] = None,
		detach_window_selection: bool = True,
	):
		super().__init__()
		self.topk = topk
		self.qk_dim = qk_dim
		self.scale = qk_scale or qk_dim ** -0.5
		self.lrc = lrc if lrc is not None else LoadReferenceCalibration(use_lrc=False)
		self.detach_window_selection = detach_window_selection
		self.act = nn.Softmax(dim=-1)

	def forward(
		self,
		q_win: Tensor,
		k_win: Tensor,
		support_desc: Tensor,
		support_ref: Tensor,
	) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
		if k_win.dim() == 4:
			k_win = rearrange(k_win, "b s p c -> b (s p) c")
		if self.detach_window_selection:
			q_win = q_win.detach()
			k_win = k_win.detach()
		score_raw = (q_win * self.scale) @ k_win.transpose(-2, -1)
		score_calibrated, diag = self.lrc(score_raw, support_desc, support_ref)
		topk = min(self.topk, score_calibrated.size(-1))
		topk_score, topk_index = torch.topk(score_calibrated, k=topk, dim=-1)
		topk_weight = self.act(topk_score)
		diag["topk_index"] = topk_index
		diag["topk_weight"] = topk_weight
		return topk_weight, topk_index, diag


class EvidenceGate(nn.Module):
	"""Gates cross-view context injection using target and support diagnostics."""

	def __init__(self, use_gate: bool = True, hidden_dim: int = 16, init_bias: float = 2.0):
		super().__init__()
		self.use_gate = use_gate
		self.mlp = nn.Sequential(
			nn.Linear(3, hidden_dim),
			nn.ReLU(inplace=True),
			nn.Linear(hidden_dim, 1),
		)
		nn.init.zeros_(self.mlp[-1].weight)
		nn.init.constant_(self.mlp[-1].bias, init_bias)

	def forward(
		self,
		target_dev: Tensor,
		weighted_support_dev: Tensor,
		weighted_overuse: Tensor,
	) -> Tuple[Tensor, Dict[str, Tensor]]:
		if not self.use_gate:
			gate = torch.ones_like(target_dev)
		else:
			gate_input = torch.cat([target_dev, weighted_support_dev, weighted_overuse], dim=-1)
			gate = torch.sigmoid(self.mlp(gate_input))
		return gate, {"gate": gate}


class KVG(nn.Module):
	"""Same gather semantics as MVAD's KVG."""

	def forward(self, r_idx: Tensor, r_weight: Tensor, kv: Tensor) -> Tensor:
		n, v, p2, w2, c_kv = kv.size()
		topk = r_idx.size(-1)
		return torch.gather(
			kv.view(n, 1, v * p2, w2, c_kv).expand(-1, p2, -1, -1, -1),
			dim=2,
			index=r_idx.view(n, p2, topk, 1, 1).expand(-1, -1, -1, w2, c_kv),
		)


class MVREC_MVAS(nn.Module):
	"""MV-REC replacement for MVAD's MVAS evidence-selection internals."""

	def __init__(
		self,
		d_model: int,
		n_win: int,
		num_heads: int,
		topk: int,
		auto_pad: bool = True,
		scale_id: Optional[int] = None,
		ref_bank: Optional[ReferenceBank] = None,
		ref_path: Optional[str] = None,
		class_aware: bool = False,
		mvrec_cfg: Optional[Union[Dict[str, Any], Any]] = None,
	):
		super().__init__()
		self.d_model = d_model
		self.n_win = n_win
		self.num_heads = num_heads
		self.topk = topk
		self.auto_pad = auto_pad
		self.scale_id = scale_id
		self.scale = self.d_model ** -0.5
		self.no_reference_mode = _as_bool(_cfg_get(mvrec_cfg, "no_reference_mode", False))
		self.collect_diagnostics = _as_bool(_cfg_get(mvrec_cfg, "collect_diagnostics", False))
		self.use_key_projection = _as_bool(_cfg_get(mvrec_cfg, "use_key_projection", False))

		self.ref_bank = ref_bank if ref_bank is not None else ReferenceBank(
			ref_path=ref_path,
			class_aware=class_aware,
			no_reference_mode=self.no_reference_mode,
		)
		self.query_veil = QueryVeil(
			d_model=d_model,
			gamma=float(_cfg_get(mvrec_cfg, "gamma", 10.0)),
			veil_tau=float(_cfg_get(mvrec_cfg, "veil_tau", 0.3)),
			random_mask_ratio=float(_cfg_get(mvrec_cfg, "random_mask_ratio", 0.1)),
			query_mask_cap=float(_cfg_get(mvrec_cfg, "query_mask_cap", 1.0)),
			use_query_veil=_as_bool(_cfg_get(mvrec_cfg, "use_query_veil", True), True),
			use_random_mask=_as_bool(_cfg_get(mvrec_cfg, "use_random_mask", True), True),
		)
		self.lrc = LoadReferenceCalibration(
			lambda_lrc=float(_cfg_get(mvrec_cfg, "lambda_lrc", 0.5)),
			rho=float(_cfg_get(mvrec_cfg, "rho", 1.5)),
			temperature=float(_cfg_get(mvrec_cfg, "temperature", 1.0)),
			detach_calibration=_as_bool(_cfg_get(mvrec_cfg, "detach_calibration", True), True),
			use_lrc=_as_bool(_cfg_get(mvrec_cfg, "use_lrc", True), True),
			use_load=_as_bool(_cfg_get(mvrec_cfg, "use_load", True), True),
			use_reference_deviation=_as_bool(_cfg_get(mvrec_cfg, "use_reference_deviation", True), True),
		)
		self.selector = MVRECSelector(
			qk_dim=d_model,
			topk=topk,
			qk_scale=self.scale,
			lrc=self.lrc,
			detach_window_selection=_as_bool(_cfg_get(mvrec_cfg, "detach_window_selection", True), True),
		)
		self.evidence_gate = EvidenceGate(
			use_gate=_as_bool(_cfg_get(mvrec_cfg, "use_gate", True), True),
			hidden_dim=int(_cfg_get(mvrec_cfg, "gate_hidden_dim", 16)),
			init_bias=float(_cfg_get(mvrec_cfg, "gate_init_bias", 2.0)),
		)
		self.kv_gather = KVG()
		self.attn_act = nn.Softmax(dim=-1)
		self.key_norm = nn.LayerNorm(d_model, eps=1e-6)
		self.key_proj = nn.Linear(d_model, d_model)
		_identity_linear(self.key_proj)
		self.last_diag: Dict[str, Tensor] = {}

	def set_collect_diagnostics(self, enabled: bool = True) -> None:
		self.collect_diagnostics = enabled

	def _shape_error(self, name: str, got: Sequence[int], expected: Sequence[Any], view_id: Optional[int], h: int, w: int) -> ValueError:
		return ValueError(
			f"MVREC_MVAS shape error at scale={self.scale_id}, view={view_id}, H={h}, W={w}: "
			f"{name} shape {tuple(got)} != expected {tuple(expected)}"
		)

	def _assert_shape(self, name: str, tensor: Tensor, expected: Sequence[Any], view_id: Optional[int], h: int, w: int) -> None:
		if len(tensor.shape) != len(expected):
			raise self._shape_error(name, tensor.shape, expected, view_id, h, w)
		for got, exp in zip(tensor.shape, expected):
			if exp is not None and got != exp:
				raise self._shape_error(name, tensor.shape, expected, view_id, h, w)

	def _pad_inputs(self, cv_feature: Tensor, mv_feature: Tensor, pos_embed: Optional[Tensor]) -> Tuple[Tensor, Tensor, Optional[Tensor], int, int, int, int, int, int]:
		if self.auto_pad:
			n, h_in, w_in, _ = cv_feature.size()
			pad_l = pad_t = 0
			pad_r = (self.n_win - w_in % self.n_win) % self.n_win
			pad_b = (self.n_win - h_in % self.n_win) % self.n_win
			cv_feature_p = F.pad(cv_feature, (0, 0, pad_l, pad_r, pad_t, pad_b))
			mv_feature_p = F.pad(mv_feature, (0, 0, pad_l, pad_r, pad_t, pad_b))
			pos_embed_p = F.pad(pos_embed, (0, 0, pad_l, pad_r, pad_t, pad_b)) if pos_embed is not None else None
			_, h, w, _ = cv_feature_p.size()
			return cv_feature_p, mv_feature_p, pos_embed_p, h_in, w_in, h, w, pad_r, pad_b

		n, h, w, _ = cv_feature.size()
		if h % self.n_win != 0 or w % self.n_win != 0:
			raise ValueError(f"MVREC_MVAS requires divisible H/W when auto_pad=False, got H={h}, W={w}, n_win={self.n_win}")
		return cv_feature, mv_feature, pos_embed, h, w, h, w, 0, 0

	def _collect(self, diag: Dict[str, Tensor]) -> None:
		if not self.collect_diagnostics:
			self.last_diag = {}
			return
		self.last_diag = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in diag.items()}

	def forward(
		self,
		cv_feature: Tensor,
		mv_feature: Tensor,
		pos_embed: Optional[Tensor] = None,
		scale_id: Optional[int] = None,
		view_id: Optional[int] = None,
		support_view_ids: Optional[Sequence[int]] = None,
		cls_id: Optional[Union[Any, Sequence[Any]]] = None,
	) -> Tensor:
		scale_id = self.scale_id if scale_id is None else scale_id
		if support_view_ids is None:
			support_view_ids = list(range(mv_feature.size(1)))

		cv_feature_p, mv_feature_p, pos_embed_p, h_in, w_in, h, w, pad_r, pad_b = self._pad_inputs(
			cv_feature, mv_feature, pos_embed
		)
		b, _, _, c = cv_feature_p.size()
		s = mv_feature_p.size(1)
		p = self.n_win * self.n_win
		self._assert_shape("cv_feature", cv_feature_p, (b, h, w, self.d_model), view_id, h, w)
		self._assert_shape("mv_feature", mv_feature_p, (b, s, h, w, self.d_model), view_id, h, w)

		cv_patch = rearrange(cv_feature_p, "b (j ph) (i pw) c -> b (j i) ph pw c", j=self.n_win, i=self.n_win)
		mv_patch = rearrange(mv_feature_p, "b s (j ph) (i pw) c -> b s (j i) ph pw c", j=self.n_win, i=self.n_win)
		pos_patch = None
		if pos_embed_p is not None:
			pos_patch = rearrange(pos_embed_p, "b (j ph) (i pw) c -> b (j i) ph pw c", j=self.n_win, i=self.n_win)

		target_desc = cv_patch.mean(dim=(2, 3))
		support_desc = mv_patch.mean(dim=(3, 4))
		support_desc_flat = rearrange(support_desc, "b s p c -> b (s p) c")
		self._assert_shape("target_desc", target_desc, (b, p, c), view_id, h, w)
		self._assert_shape("support_desc_flat", support_desc_flat, (b, s * p, c), view_id, h, w)

		if self.no_reference_mode:
			target_ref = target_desc.detach()
			support_ref = support_desc_flat.detach()
		else:
			target_ref = self.ref_bank.get_target(scale_id, int(view_id), b, cv_feature.device, cls_id=cls_id)
			support_ref = self.ref_bank.get_support(scale_id, support_view_ids, b, cv_feature.device, cls_id=cls_id)
		self._assert_shape("target_ref", target_ref, (b, p, c), view_id, h, w)
		self._assert_shape("support_ref", support_ref, (b, s * p, c), view_id, h, w)

		pos_win = pos_patch.mean(dim=(2, 3)) if pos_patch is not None else None
		q_win, veil_diag = self.query_veil(target_desc=target_desc, target_ref=target_ref, pos_win=pos_win)
		k_win = self.key_proj(self.key_norm(support_desc_flat)) if self.use_key_projection else support_desc_flat
		topk_weight, topk_index, sel_diag = self.selector(
			q_win=q_win,
			k_win=k_win,
			support_desc=support_desc_flat,
			support_ref=support_ref,
		)
		self._assert_shape("score_raw", sel_diag["score_raw"], (b, p, s * p), view_id, h, w)
		self._assert_shape("score_calibrated", sel_diag["score_calibrated"], (b, p, s * p), view_id, h, w)
		self._assert_shape("topk_index", topk_index, (b, p, min(self.topk, s * p)), view_id, h, w)

		q_patch_for_attention = cv_patch + pos_patch if pos_patch is not None else cv_patch
		q_pix = rearrange(q_patch_for_attention, "b p ph pw c -> b p (ph pw) c")
		kv_pix = rearrange(mv_patch, "b s p ph pw c -> b s p (ph pw) c")
		kv_pix_sel = self.kv_gather(r_idx=topk_index, r_weight=topk_weight, kv=kv_pix)
		k_pix_sel = rearrange(kv_pix_sel, "b p k w2 (m hc) -> (b p) m hc (k w2)", m=self.num_heads)
		v_pix_sel = rearrange(kv_pix_sel, "b p k w2 (m hc) -> (b p) m (k w2) hc", m=self.num_heads)
		q_pix = rearrange(q_pix, "b p w2 (m hc) -> (b p) m w2 hc", m=self.num_heads)
		attn_weight = self.attn_act((q_pix * self.scale) @ k_pix_sel)
		out_seq = attn_weight @ v_pix_sel
		out_win = rearrange(out_seq, "(b p) m w2 hc -> b p w2 (m hc)", b=b, p=p)

		support_dev = sel_diag["support_dev"]
		overuse = sel_diag["overuse"]
		gather_dev = torch.gather(support_dev.unsqueeze(1).expand(-1, p, -1), 2, topk_index)
		gather_overuse = torch.gather(overuse.unsqueeze(1).expand(-1, p, -1), 2, topk_index)
		weighted_support_dev = (topk_weight * gather_dev).sum(dim=-1, keepdim=True)
		weighted_overuse = (topk_weight * gather_overuse).sum(dim=-1, keepdim=True)
		gate, gate_diag = self.evidence_gate(
			target_dev=veil_diag["target_dev"],
			weighted_support_dev=weighted_support_dev,
			weighted_overuse=weighted_overuse,
		)
		out_win = out_win * gate.unsqueeze(2)
		out = rearrange(
			out_win,
			"b (j i) (ph pw) c -> b (j ph) (i pw) c",
			j=self.n_win,
			i=self.n_win,
			ph=h // self.n_win,
			pw=w // self.n_win,
		)
		if self.auto_pad and (pad_r > 0 or pad_b > 0):
			out = out[:, :h_in, :w_in, :].contiguous()
		self._assert_shape("context output", out, (b, h_in, w_in, c), view_id, h, w)

		diag = {}
		diag.update(veil_diag)
		diag.update(sel_diag)
		diag.update(gate_diag)
		diag["weighted_support_dev"] = weighted_support_dev
		diag["weighted_overuse"] = weighted_overuse
		self._collect(diag)
		return out
