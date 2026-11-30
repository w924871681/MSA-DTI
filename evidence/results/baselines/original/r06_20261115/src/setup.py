from common import *
if not (O/'source_tasks.json').exists():prepare()
write(O/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(),source_tasks=80))
