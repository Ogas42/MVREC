from configs.mvad.mvad_realiad import cfg as base_cfg


class cfg(base_cfg):
	def __init__(self):
		super().__init__()
		self.data.type = "RealIAD_MV_Split"
		self.data.image_root = r"F:\realiad\realiad_256"
		self.data.json_root = r"F:\realiad\realiad_jsons"

