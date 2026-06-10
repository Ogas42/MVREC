from configs.mvad.mvad_realiad_mvrec import cfg as mvrec_cfg


class cfg(mvrec_cfg):
	def __init__(self):
		super().__init__()
		self.vis_dir = "realiad_mvad_mvrec_no_reference_debug"
		self.model.kwargs["mvrec_ref_path"] = None
		self.model.kwargs["mvrec"].no_reference_mode = True
