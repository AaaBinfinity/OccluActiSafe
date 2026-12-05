"""N18 Town05_Opt 补采入口。启动专用 CARLA 实例，记录来源和每一项收尾。"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(.25)
        return sock.connect_ex(("127.0.0.1",port)) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--port",type=int,default=2180)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--independent",action="store_true",help="采集事前登记的独立新路段与车型")
    parser.add_argument("--bridge",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.bridge:
        from occluactisafe.simulation.n18_capture import capture
        return capture(args.port,args.output,independent=args.independent)
    if not 1024 <= args.port <= 65532:
        raise ValueError("CARLA 专用端口范围非法")
    dataset = args.data_root.resolve()
    server_root = dataset/"environments/carla_0.9.16_server"
    server = server_root/"CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe"
    bridge = dataset/"environments/carla_bridge_py311/Scripts/python.exe"
    if not server.is_file() or not bridge.is_file():
        raise FileNotFoundError("本机 Windows 服务端或桥接 Python 缺失")
    if any(listening(port) for port in (args.port,args.port+1,args.port+2)):
        raise RuntimeError("专用端口被占用，不能连接未知服务")
    default_root = dataset/"artifacts/节点资料/N18_相机标定与视频融合/02_运行产物"
    output = args.output.resolve() if args.output else default_root/("n18_carla_capture_"+uuid4().hex)
    if not output.is_relative_to((dataset/"artifacts").resolve()):
        raise ValueError("采集产物须位于项目数据盘 artifacts")
    output.mkdir(parents=True,exist_ok=False)
    print(output,flush=True)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    args_ue = [str(server),"/Game/Carla/Maps/Town05_Opt",f"-carla-rpc-port={args.port}",
               "-RenderOffScreen","-nosound","-quality-level=Epic","-unattended"]
    proof = {"commit":commit,"arguments":args_ue,"pid":None,"port":args.port,"status":"running",
             "independent":args.independent}
    path = output/"专用服务与退出.json"
    def save():
        path.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding="utf-8")
    save()
    server_process = None
    try:
        with (output/"专用服务端日志.txt").open("wb") as log:
            server_process = subprocess.Popen(args_ue,cwd=server_root,stdout=log,stderr=subprocess.STDOUT,
                                               creationflags=subprocess.CREATE_NO_WINDOW)
            proof["pid"] = server_process.pid
            save()
            deadline = time.monotonic()+120
            while not listening(args.port):
                if server_process.poll() is not None or time.monotonic()>=deadline:
                    raise RuntimeError(f"独立服务端未就绪，退出码 {server_process.poll()}")
                time.sleep(.5)
            with (output/"采集客户端日志.txt").open("wb") as client_log:
                subprocess.run([str(bridge),"-X","utf8","-B",str(Path(__file__).resolve()),"--bridge",
                                "--port",str(args.port),"--output",str(output),
                                *(["--independent"] if args.independent else [])],check=True,
                               stdout=client_log,stderr=subprocess.STDOUT,timeout=420,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            proof["status"] = "completed"
    except BaseException as error:
        proof.update(status="failed", reason=repr(error))
        raise
    finally:
        if server_process is not None:
            if server_process.poll() is None:
                server_process.terminate()
            proof["server_exit_code"] = server_process.wait(timeout=15)
        proof["owned_port_closed"] = not listening(args.port)
        save()


if __name__ == "__main__":
    main()
