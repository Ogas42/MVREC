from configs.mvad.mvad_realiad_split import cfg as split_cfg


class cfg(split_cfg):
	def __init__(self):
		super().__init__()
		self.data.cls_names = ["audiojack"]
		self.epoch_full = 1
		self.test_start_epoch = 1
		self.test_per_epoch = 1
		self.batch_train = 1
		self.batch_test_per = 1
		self.fvcore_is = False
		self.trainer.epoch_full = 1
		self.trainer.test_start_epoch = 1
		self.trainer.test_per_epoch = 1
		self.trainer.data.batch_size = 1
		self.trainer.data.batch_size_per_gpu_test = 1
		self.trainer.data.num_workers_per_gpu = 0
		self.trainer.data.persistent_workers = False
		self.logging.train_log_per = 20
		self.logging.test_log_per = 20
		self.trainer.logdir_sub = "quick_audiojack_baseline"

