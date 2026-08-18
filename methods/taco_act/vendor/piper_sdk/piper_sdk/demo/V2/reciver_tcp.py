# visualize_poses_live_tcp.py
import socket, threading, collections, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

HOST = "0.0.0.0"
PORT = 8000
BUFFER = 5000  # 显示最近 N 个点

L_buf = collections.deque(maxlen=BUFFER)  # 左手点
R_buf = collections.deque(maxlen=BUFFER)  # 右手点

# 状态（可选：观察 Grip/Trigger/Pause/Exit）
state = {
    "LGrip": "F", "RGrip": "F",
    "LTrig": "F", "RTrig": "F",
    "PauseL": "F", "PauseR": "F",
    "EXIT":   "F"
}

# 正则匹配 LPos/RPos 的 "(x, y, z)"，兼容空格
POS_RE = re.compile(r"""
    (?P<tag>LPos|RPos)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

def parse_line(line: str):
    """
    解析一行发送的数据：
      LGrip=F;RGrip=T;LTrig=F;RTrig=T;LPos: (0.123, 0.456, 0.789) LRot: (...);RPos: (...);RRot: (...);
    或者：
      PauseL=T
      PauseR=T
      EXIT=T
    返回：可更新 L_buf / R_buf 的坐标，以及更新状态字典
    """
    line = line.strip()
    if not line:
        return

    # 单键事件（无分号也可）
    if line in ("PauseL=T", "PauseL=F"):
        state["PauseL"] = line.split("=")[1]
        return
    if line in ("PauseR=T", "PauseR=F"):
        state["PauseR"] = line.split("=")[1]
        return
    if line in ("EXIT=T", "EXIT=F"):
        state["EXIT"] = line.split("=")[1]
        return

    # 分号切片，拿到 LGrip/RGrip/LTrig/RTrig
    # 允许结尾有分号
    parts = [p for p in line.split(";") if p]
    for p in parts:
        kv = p.split("=", 1)
        if len(kv) == 2:
            k, v = kv[0].strip(), kv[1].strip()
            if k in state:
                state[k] = v

    # 位置解析：扫描整行（不依赖分号）
    for m in POS_RE.finditer(line):
        tag = m.group("tag")  # LPos / RPos
        try:
            x = float(m.group("x")); y = float(m.group("y")); z = float(m.group("z"))
        except ValueError:
            continue
        if tag == "LPos":
            L_buf.append((x, y, z))
        elif tag == "RPos":
            R_buf.append((x, y, z))

def client_thread(conn, addr):
    try:
        # 逐行读取到换行（Quest 端每次会很短，可能一行即断）
        with conn:
            data = b""
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
                # 拆行处理
                while b"\n" in data:
                    line, data = data.split(b"\n", 1)
                    try:
                        s = line.decode("ascii", errors="ignore").strip()
                    except:
                        s = ""
                    if s:
                        parse_line(s)
    except Exception as e:
        print(f"[Client {addr}] error: {e}")

def tcp_server():
    print(f"Listening TCP on {HOST}:{PORT}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(32)
    while True:
        conn, addr = srv.accept()
        t = threading.Thread(target=client_thread, args=(conn, addr), daemon=True)
        t.start()

def set_axes_equal(ax):
    xs, ys, zs = [], [], []
    if L_buf:
        A = np.array(L_buf); xs += A[:,0].tolist(); ys += A[:,1].tolist(); zs += A[:,2].tolist()
    if R_buf:
        B = np.array(R_buf); xs += B[:,0].tolist(); ys += B[:,1].tolist(); zs += B[:,2].tolist()
    if not xs:
        ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.5, 0.5); ax.set_zlim(-0.5, 0.5); return
    xs, ys, zs = np.array(xs), np.array(ys), np.array(zs)
    xr = xs.max() - xs.min(); yr = ys.max() - ys.min(); zr = zs.max() - zs.min()
    r = max(xr, yr, zr) if max(xr, yr, zr) > 1e-6 else 1.0
    xm = (xs.max() + xs.min()) / 2; ym = (ys.max() + ys.min()) / 2; zm = (zs.max() + zs.min()) / 2
    ax.set_xlim(xm - r/2, xm + r/2)
    ax.set_ylim(ym - r/2, ym + r/2)
    ax.set_zlim(zm - r/2, zm + r/2)

def main():
    threading.Thread(target=tcp_server, daemon=True).start()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("Controller Live 3D (TCP)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")

    left_pts  = ax.scatter([], [], [], s=5, alpha=0.7, label="Left")
    right_pts = ax.scatter([], [], [], s=5, alpha=0.7, label="Right")
    left_ln,  = ax.plot([], [], [], linewidth=1, alpha=0.8)
    right_ln, = ax.plot([], [], [], linewidth=1, alpha=0.8)
    ax.legend()

    # 状态栏（可选）
    txt = ax.text2D(0.02, 0.98, "", transform=ax.transAxes)

    def update(_):
        if L_buf:
            A = np.array(L_buf)
            left_pts._offsets3d = (A[:,0], A[:,1], A[:,2])
            left_ln.set_data(A[:,0], A[:,1]); left_ln.set_3d_properties(A[:,2])
        if R_buf:
            B = np.array(R_buf)
            right_pts._offsets3d = (B[:,0], B[:,1], B[:,2])
            right_ln.set_data(B[:,0], B[:,1]); right_ln.set_3d_properties(B[:,2])

        set_axes_equal(ax)
        txt.set_text(f"LGrip={state['LGrip']} RGrip={state['RGrip']}  "
                     f"LTrig={state['LTrig']} RTrig={state['RTrig']}  "
                     f"PauseL={state['PauseL']} PauseR={state['PauseR']}  EXIT={state['EXIT']}")
        return left_pts, right_pts, left_ln, right_ln, txt

    ani = FuncAnimation(fig, update, interval=50)  # 10 Hz 刷新
    plt.show()

if __name__ == "__main__":
    main()
