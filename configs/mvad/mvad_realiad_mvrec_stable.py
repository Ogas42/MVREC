from configs.mvad.mvad_realiad_mvrec import cfg as mvrec_cfg


class cfg(mvrec_cfg):
	def __init__(self):
		super().__init__()
		self.vis_dir = "realiad_mvad_mvrec_stable"
		self.model.kwargs["mvrec"].use_query_veil = True
		self.model.kwargs["mvrec"].use_query_veil_repeated = False
		self.model.kwargs["mvrec"].use_lrc = True
		self.model.kwargs["mvrec"].use_load = True
		self.model.kwargs["mvrec"].use_reference_deviation = True
		self.model.kwargs["mvrec"].use_gate = True
		self.model.kwargs["mvrec"].use_random_mask = False
		self.model.kwargs["mvrec"].random_mask_ratio = 0.0
		self.model.kwargs["mvrec"].lambda_lrc = 0.25
		self.model.kwargs["mvrec"].gate_init_bias = 6.0
		self.model.kwargs["mvrec"].use_key_projection = False
