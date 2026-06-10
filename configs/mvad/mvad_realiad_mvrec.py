from argparse import Namespace

from configs.mvad.mvad_realiad import cfg as base_cfg


class cfg(base_cfg):
	def __init__(self):
		super().__init__()
		self.vis_dir = "realiad_mvad_mvrec"
		self.data.type = "RealIAD_MV_Split"
		self.data.image_root = r"F:\realiad\realiad_256"
		self.data.json_root = r"F:\realiad\realiad_jsons"
		self.model.name = "mvad_mvrec"
		self.model.kwargs = dict(
			pretrained=False,
			checkpoint_path="",
			strict=False,
			model_t=self.model_t,
			model_s=self.model_s,
			use_mvrec=True,
			mvrec_ref_path="./refs/realiad_mvrec_ref.pt",
			mvrec_class_aware=False,
			mvrec=Namespace(
				gamma=10.0,
				veil_tau=0.3,
				random_mask_ratio=0.0,
				query_mask_cap=0.35,
				lambda_lrc=0.5,
				rho=1.5,
				temperature=1.0,
				use_query_veil=True,
				use_lrc=True,
				use_load=True,
				use_reference_deviation=True,
				use_gate=True,
				use_random_mask=False,
				use_query_veil_repeated=False,
				gate_hidden_dim=16,
				gate_init_bias=6.0,
				detach_calibration=True,
				detach_window_selection=True,
				collect_diagnostics=False,
				no_reference_mode=False,
			),
		)
