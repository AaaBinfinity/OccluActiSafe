"""按联合评测封存的原始字节核验检出，必要时从 Git 恢复临时评分副本。"""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


COMMIT = "7fbb8fcd95e93dd956a723011b45e4b446b42b0f"
MANIFEST = "617a018021d5f065577e0828f2cb0e8a9db59fd88491e27d20061f391238acdb"
ALGORITHM = "1f9b6f3c99ef8261682441d3547ec7c9700c053cd579a3f21e0570da71904f0c"
VRU_ALGORITHM = "dd6c40961694604dc6abb001bf71b5bb5c7929707083ab72c8a0bc1d3a68afb2"
# 联合评分从这一项读取官方权重的目录。原运行包包含此项，受保护源清单不含它。
LOCAL_SETTINGS = {
    "configs/experiments/n17_local_fast.py": "9a8f2afa13a376a79c449445b657c5169bd9a9684c7d20debde0b9c08523738d"
}
MANIFEST_PATH = "03_验收证据/n17_site_20261205/诊断与复核/联合评分冻结源码SHA.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen_bytes(current, expected, name):
    if digest(current) == expected:
        return current
    lf = current.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    candidates = [lf, crlf]
    # 原包的四个文件是 CRLF 正文、最后一行 LF。仍逐字节验证原来的 SHA。
    if crlf.endswith(b"\r\n"):
        candidates.append(crlf[:-2] + b"\n")
    for candidate in candidates:
        if digest(candidate) == expected:
            return candidate
    raise ValueError("文件内容与冻结 SHA 不符，无法通过 LF/CRLF 还原：" + name)


def check_files(root, expected):
    root = Path(root).resolve()
    different = []
    for name, checksum in expected.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("缺少冻结项目文件或路径越界：" + name)
        data = path.read_bytes()
        if frozen_bytes(data, checksum, name) != data:
            different.append(name)
    return different


def restore(root, destination, registration, expected):
    # archive 始终读取指定提交，不使用用户工作区的暂存区或筛选器应用后的字节。
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "archive",
            "--format=zip",
            COMMIT,
            "--",
            "src",
            "scripts",
            "configs",
            "pyproject.toml",
            "uv.lock",
        ]
    )
    with ZipFile(io.BytesIO(raw)) as archive:
        for name, checksum in expected.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(frozen_bytes(archive.read(name), checksum, name))
    (destination / ".n17_source_version.json").write_bytes(registration)
    if check_files(destination, expected):
        raise ValueError("临时副本逐文件原始 SHA 不符")


def inspect_loaded(root, node, admit):
    from occluactisafe.experiments import detector_joint_evaluation as joint, detector_vru

    if Path(joint.__file__).resolve().parents[3] != root:
        raise ValueError("导入的评分器不属于已核验的源码目录")
    if (
        joint.algorithm_sha() != ALGORITHM
        or digest(Path(detector_vru.__file__).read_bytes()) != VRU_ALGORITHM
    ):
        raise ValueError("联合评测算法原始 SHA 不符")
    if joint.ev.load_config()["_config_sha256"] != joint.ev.BASE:
        raise ValueError("联合评测原始配置 SHA 不符")
    return joint.verify_admission(node) if admit else None


def check_runtime(root, node, *, admit=False):
    """仅 admit=True 时调用原评分器的完整准入检查。其它情况只读注册源码和配置。"""
    root = Path(root).resolve()
    node = Path(node).resolve()
    registration = (node / MANIFEST_PATH).read_bytes()
    if digest(registration) != MANIFEST:
        raise ValueError("硬盘联合评分冻结源码清单 SHA 不符")
    meta = json.loads(registration)
    if meta["source_commit"] != COMMIT or len(meta["files"]) != 213:
        raise ValueError("联合评测源码提交或文件数量不符")
    expected = {**meta["files"], **LOCAL_SETTINGS}
    different = check_files(root, meta["files"])
    auxiliary_eol = check_files(root, LOCAL_SETTINGS)
    if different:
        # 只在独立解释器导入临时副本，防止 sys.modules 复用原工作树的评分器。
        with TemporaryDirectory(prefix="n17_joint_runtime_") as temp:
            isolated = Path(temp).resolve()
            restore(root, isolated, registration, expected)
            output = isolated / "审核返回.json"
            # 将已加载的本工具源码以路径导入，它的第三方项目依赖只会在函数内加载。
            child = (
                "import importlib.util,json,pathlib,sys\n"
                "helper,root,node,mode,out=sys.argv[1:]\n"
                "sys.path.insert(0,str(pathlib.Path(root)/'src'))\n"
                "spec=importlib.util.spec_from_file_location('n17_recovery',helper)\n"
                "module=importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\n"
                "result=module.inspect_loaded(pathlib.Path(root),pathlib.Path(node),mode=='admit')\n"
                "pathlib.Path(out).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')\n"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    child,
                    str(Path(__file__).resolve()),
                    str(isolated),
                    str(node),
                    "admit" if admit else "check",
                    str(output),
                ],
                check=True,
            )
            result = json.loads(output.read_text(encoding="utf8"))
    else:
        result = inspect_loaded(root, node, admit)
    proof = dict(
        source_commit=COMMIT,
        manifest_sha256=MANIFEST,
        algorithm_sha256=ALGORITHM,
        vru_algorithm_sha256=VRU_ALGORITHM,
        registered_files=len(meta["files"]),
        auxiliary_settings_sha256=LOCAL_SETTINGS,
        auxiliary_line_endings=auxiliary_eol,
        restored_line_endings=different,
        mode="verified_git_snapshot" if different else "verified_worktree",
    )
    return proof, result
