"""锁定本项目已核验版本的 CUDA NMS 路径，按真实调用计数。"""
from contextlib import ExitStack, contextmanager
import hashlib
from pathlib import Path
import sys


ULTRA_NMS_SHA = '386cd0e3e38fddef5d434fbcfd58264bedfa37295534e9a2b7174a3436d4db62'
TV_BOXES_SHA = '998e76fc90c3aefdbae5e21673e0f0760db79715e9a3fccd4b26acecf37885aa'


def _require(value, message):
    if not value:
        raise ValueError(message)


@contextmanager
def _replace(owner, name, replacement):
    original = vars(owner)[name]
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextmanager
def locked_nms_backend(backend):
    """在当前进程核对分支、CUDA FP32 输入和正式后端调用，退出后恢复原函数。"""
    import torch
    from ultralytics.utils import nms
    _require(backend in ('original','torchvision'), '未知 NMS 后端')
    _require(hashlib.sha256(Path(nms.__file__).read_bytes()).hexdigest() == ULTRA_NMS_SHA,
             'Ultralytics NMS 文件与开发探针不同')
    tv = None
    if backend == 'torchvision':
        import torchvision as tv
        import torchvision.ops.boxes as boxes
        _require(hashlib.sha256(Path(boxes.__file__).read_bytes()).hexdigest() == TV_BOXES_SHA
                 and torch._C._dispatch_has_kernel_for_dispatch_key('torchvision::nms', 'CUDA'),
                 'torchvision CUDA NMS 缺失或与探针版本不同')
    def check_import():
        _require(('torchvision' in sys.modules) == (backend == 'torchvision'), '运行时 NMS 后端与冻结校准谱不符')
    check_import()
    report = dict(backend=backend, postprocess_calls=0, kernel_calls=0)
    high = nms.non_max_suppression
    def postprocess(*args, **kwargs):
        check_import()
        report['postprocess_calls'] += 1
        return high(*args, **kwargs)
    def checked(name, function):
        def call(boxes, scores, threshold):
            _require(name == backend and boxes.device.type == scores.device.type == 'cuda'
                     and boxes.dtype == scores.dtype == torch.float32, 'NMS 实际调用路径、设备或精度改变')
            report['kernel_calls'] += 1
            return function(boxes, scores, threshold)
        return call
    with ExitStack() as stack:
        stack.enter_context(_replace(nms,'non_max_suppression',postprocess))
        stack.enter_context(_replace(nms.TorchNMS,'nms',staticmethod(checked('original',nms.TorchNMS.nms))))
        if tv is not None:
            stack.enter_context(_replace(tv.ops,'nms',checked('torchvision',tv.ops.nms)))
        yield report
        check_import()
