from configs.mvad.mvad_realiad_mvrec import cfg as mvrec_cfg


class cfg(mvrec_cfg):
	def __init__(self):
		super().__init__()
		self.vis_dir = "realiad_mvad_mvrec_refdev_only"
		self.model.kwargs["mvrec"].use_query_veil = False
		self.model.kwargs["mvrec"].use_lrc = True
		self.model.kwargs["mvrec"].use_load = False
		self.model.kwargs["mvrec"].use_reference_deviation = True
		self.model.kwargs["mvrec"].use_gate = False

