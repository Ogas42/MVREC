from configs.mvad.mvad_realiad_mvrec import cfg as mvrec_cfg


class cfg(mvrec_cfg):
	def __init__(self):
		super().__init__()
		self.vis_dir = "realiad_mvad_mvrec_query_veil"
		self.model.kwargs["mvrec"].use_query_veil = True
		self.model.kwargs["mvrec"].use_lrc = False
		self.model.kwargs["mvrec"].use_load = False
		self.model.kwargs["mvrec"].use_reference_deviation = False
		self.model.kwargs["mvrec"].use_gate = False
		self.model.kwargs["mvrec"].use_random_mask = False
		self.model.kwargs["mvrec"].random_mask_ratio = 0.0
