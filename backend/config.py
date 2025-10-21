import warnings
from enum import Enum, unique
warnings.filterwarnings('ignore')
import os
import torch
import logging
import platform
import stat
import onnxruntime as ort

# 项目版本号
VERSION = "1.1.1"
# ×××××××××××××××××××× [不要改] start ××××××××××××××××××××
logging.disable(logging.DEBUG)  # 关闭DEBUG日志的打印
logging.disable(logging.WARNING)  # 关闭WARNING日志的打印
try:
    import torch_directml
    # Allow selecting DML device via environment variable VSR_DML_DEVICE_ID
    _dml_id_env = os.environ.get('VSR_DML_DEVICE_ID')
    if _dml_id_env is not None:
        try:
            _dml_id = int(_dml_id_env)
        except Exception:
            _dml_id = torch_directml.default_device()
    else:
        _dml_id = torch_directml.default_device()
    device = torch_directml.device(_dml_id)
    USE_DML = True
except:
    USE_DML = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LAMA_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'big-lama')
STTN_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'sttn', 'infer_model.pth')
VIDEO_INPAINT_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'video')
MODEL_VERSION = 'V4'
DET_MODEL_BASE = os.path.join(BASE_DIR, 'models')
DET_MODEL_PATH = os.path.join(DET_MODEL_BASE, MODEL_VERSION, 'ch_det')

# 查看该路径下是否有模型完整文件，没有的话合并小文件生成完整文件
# 是否使用ONNX(DirectML/AMD/Intel)
ONNX_PROVIDERS = []
available_providers = ort.get_available_providers()
for provider in available_providers:
    if provider in [
        "CPUExecutionProvider"
    ]:
        continue
    if provider not in [
        "DmlExecutionProvider",         # DirectML，适用于 Windows GPU
        "ROCMExecutionProvider",        # AMD ROCm
        "MIGraphXExecutionProvider",    # AMD MIGraphX
        "VitisAIExecutionProvider",     # AMD VitisAI，适用于 RyzenAI & Windows, 实测和DirectML性能似乎差不多
        "OpenVINOExecutionProvider",    # Intel GPU
        "MetalExecutionProvider",       # Apple macOS
        "CoreMLExecutionProvider",      # Apple macOS
        "CUDAExecutionProvider",        # Nvidia GPU
    ]:
        continue
    ONNX_PROVIDERS.append(provider)
# 添加环境变量控制是否跳过模型合并，避免磁盘不足导致失败
SKIP_MODEL_MERGE = os.environ.get('VSR_SKIP_MERGE', '0') in ['1', 'true', 'True']
# 仅在需要合并时才尝试导入 Filesplit，避免不必要的依赖失败
if not SKIP_MODEL_MERGE:
    try:
        from fsplit.filesplit import Filesplit
        _fs = Filesplit()
    except Exception:
        _fs = None
else:
    _fs = None

if _fs and 'big-lama.pt' not in os.listdir(LAMA_MODEL_PATH):
    _fs.merge(input_dir=LAMA_MODEL_PATH)

if _fs and 'inference.pdiparams' not in os.listdir(DET_MODEL_PATH):
    _fs.merge(input_dir=DET_MODEL_PATH)

if _fs and 'ProPainter.pth' not in os.listdir(VIDEO_INPAINT_MODEL_PATH):
    _fs.merge(input_dir=VIDEO_INPAINT_MODEL_PATH)

# 指定ffmpeg可执行程序路径
sys_str = platform.system()
if sys_str == "Windows":
    ffmpeg_bin = os.path.join('win_x64', 'ffmpeg.exe')
elif sys_str == "Linux":
    ffmpeg_bin = os.path.join('linux_x64', 'ffmpeg')
else:
    ffmpeg_bin = os.path.join('macos', 'ffmpeg')
FFMPEG_PATH = os.path.join(BASE_DIR, '', 'ffmpeg', ffmpeg_bin)
# 仅在不跳过合并时合并 ffmpeg 分片
if _fs and 'ffmpeg.exe' not in os.listdir(os.path.join(BASE_DIR, '', 'ffmpeg', 'win_x64')):
    _fs.merge(input_dir=os.path.join(BASE_DIR, '', 'ffmpeg', 'win_x64'))
if os.path.exists(FFMPEG_PATH):
    os.chmod(FFMPEG_PATH, stat.S_IRWXU + stat.S_IRWXG + stat.S_IRWXO)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ×××××××××××××××××××× [不要改] end ××××××××××××××××××××


@unique
class InpaintMode(Enum):
    """
    图像重绘算法枚举
    """
    STTN = 'sttn'
    LAMA = 'lama'
    PROPAINTER = 'propainter'


# ×××××××××××××××××××× [可以改] start ××××××××××××××××××××
# 是否使用h264编码，如果需要安卓手机分享生成的视频，请打开该选项
USE_H264 = True
try:
    _env_h264 = os.environ.get('VSR_USE_H264')
    if _env_h264 is not None:
        val = _env_h264.strip().lower()
        USE_H264 = val in ('1','true','yes','y')
except Exception:
    pass
# ×××××××××××××× 通用设置 start ××××××××××
"""
MODE可选算法类型
- InpaintMode.STTN 算法：对于真人视频效果较好，速度快，可以跳过字幕检测
- InpaintMode.LAMA 算法：对于动画类视频效果好，速度一般，不可以跳过字幕检测
- InpaintMode.PROPAINTER 算法： 需要消耗大量显存，速度较慢，对运动非常剧烈的视频效果较好
"""
# 【设置inpaint算法】
MODE = InpaintMode.STTN
# 【设置像素点偏差】
# 用于判断是不是非字幕区域(一般认为字幕文本框的长度是要大于宽度的，如果字幕框的高大于宽，且大于的幅度超过指定像素点大小，则认为是错误检测)
THRESHOLD_HEIGHT_WIDTH_DIFFERENCE = 10
# 用于放大mask大小，防止自动检测的文本框过小，inpaint阶段出现文字边，有残留
SUBTITLE_AREA_DEVIATION_PIXEL = 20
# 同于判断两个文本框是否为同一行字幕，高度差距指定像素点以内认为是同一行
THRESHOLD_HEIGHT_DIFFERENCE = 20
# 用于判断两个字幕文本的矩形框是否相似，如果X轴和Y轴偏差都在指定阈值内，则认为时同一个文本框
PIXEL_TOLERANCE_Y = 20  # 允许检测框纵向偏差的像素点数
PIXEL_TOLERANCE_X = 20  # 允许检测框横向偏差的像素点数
# ×××××××××× 通用设置 end ××××××××××

# ×××××××××× InpaintMode.STTN算法设置 start ××××××××××
# 以下参数仅适用STTN算法时，才生效
"""
1. STTN_SKIP_DETECTION
含义：是否使用跳过检测
效果：设置为True跳过字幕检测，会省去很大时间，但是可能误伤无字幕的视频帧或者会导致去除的字幕漏了

2. STTN_NEIGHBOR_STRIDE
含义：相邻帧数步长, 如果需要为第50帧填充缺失的区域，STTN_NEIGHBOR_STRIDE=5，那么算法会使用第45帧、第40帧等作为参照。
效果：用于控制参考帧选择的密度，较大的步长意味着使用更少、更分散的参考帧，较小的步长意味着使用更多、更集中的参考帧。

3. STTN_REFERENCE_LENGTH
含义：参数帧数量，STTN算法会查看每个待修复帧的前后若干帧来获得用于修复的上下文信息
效果：调大会增加显存占用，处理效果变好，但是处理速度变慢

4. STTN_MAX_LOAD_NUM
含义：STTN算法每次最多加载的视频帧数量
效果：设置越大速度越慢，但效果越好
注意：要保证STTN_MAX_LOAD_NUM大于STTN_NEIGHBOR_STRIDE和STTN_REFERENCE_LENGTH
"""
STTN_SKIP_DETECTION = True
try:
    _env_skip = os.environ.get('VSR_STTN_SKIP_DETECTION')
    if _env_skip is not None:
        val = _env_skip.strip().lower()
        STTN_SKIP_DETECTION = val in ('1','true','yes','y')
except Exception:
    pass
# 参考帧步长
STTN_NEIGHBOR_STRIDE = 3
try:
    _env_nstride = os.environ.get('VSR_STTN_NEIGHBOR_STRIDE')
    if _env_nstride:
        STTN_NEIGHBOR_STRIDE = max(1, int(_env_nstride))
except Exception:
    pass

STTN_REFERENCE_LENGTH = 6
try:
    _env_ref = os.environ.get('VSR_STTN_REF_LEN') or os.environ.get('VSR_STTN_REFERENCE_LENGTH')
    if _env_ref:
        STTN_REFERENCE_LENGTH = max(2, int(_env_ref))
except Exception:
    pass


# 设置STTN算法最大同时处理的帧数量
STTN_MAX_LOAD_NUM = 24
# Ensure STTN_MAX_LOAD_NUM check will be applied after its definition
# Ensure load num is not smaller than stride*ref
if STTN_MAX_LOAD_NUM < STTN_REFERENCE_LENGTH * STTN_NEIGHBOR_STRIDE:
    STTN_MAX_LOAD_NUM = STTN_REFERENCE_LENGTH * STTN_NEIGHBOR_STRIDE
# Add env override for STTN_MAX_LOAD_NUM
try:
    _env_maxload = os.environ.get('VSR_STTN_MAX_LOAD_NUM')
    if _env_maxload:
        STTN_MAX_LOAD_NUM = max(STTN_REFERENCE_LENGTH * STTN_NEIGHBOR_STRIDE, int(_env_maxload))
except Exception:
    pass
# ×××××××××× InpaintMode.STTN算法设置 end ××××××××××

# ×××××××××× InpaintMode.PROPAINTER算法设置 start ××××××××××
# 【根据自己的GPU显存大小设置】最大同时处理的图片数量，设置越大处理效果越好，但是要求显存越高
# 1280x720p视频设置80需要25G显存，设置50需要19G显存
# 720x480p视频设置80需要8G显存，设置50需要7G显存
PROPAINTER_MAX_LOAD_NUM = 70
# ×××××××××× InpaintMode.PROPAINTER算法设置 end ××××××××××

# ×××××××××× InpaintMode.LAMA算法设置 start ××××××××××
# Hybrid acceleration: use LAMA for short intervals in STTN mode
STTN_LAMA_FALLBACK_MAX_LEN = 3
try:
    _env_fallback = os.environ.get('VSR_STTN_LAMA_FALLBACK_MAX_LEN')
    if _env_fallback:
        STTN_LAMA_FALLBACK_MAX_LEN = max(1, int(_env_fallback))
except Exception:
    pass
# 是否开启极速模式，开启后不保证inpaint效果，仅仅对包含文本的区域文本进行去除
LAMA_SUPER_FAST = False
try:
    _env_lama_fast = os.environ.get('VSR_LAMA_SUPER_FAST')
    if _env_lama_fast is not None:
        val = _env_lama_fast.strip().lower()
        LAMA_SUPER_FAST = val in ('1','true','yes','y')
except Exception:
    pass
# ×××××××××× InpaintMode.LAMA算法设置 end ××××××××××
# ×××××××××××××××××××× [可以改] end ××××××××××××××××××××
