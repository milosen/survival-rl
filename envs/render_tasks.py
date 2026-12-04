"""Renderings of the benchmark tasks for the thesis figures.

    MUJOCO_GL=glfw uv run --extra safety --extra stabilize-avoid python envs/render_tasks.py [--out DIR]

writes into DIR (default figures/)
  - safety_gym_tasks.png: the eight Safety-Gymnasium tasks of Chapter 4 (and of the budgeted
    experiments of Chapter 3), one MuJoCo frame each after a reset (thesis: graphics/crl/);
  - stabilize_avoid_tasks.pdf (thesis: graphics/sdh/): the state spaces of the two stabilize-avoid tasks of Chapter 3,
    drawn from the task definitions of the efppo package (constraint set, goal set, evaluation start states),
    with the F-16 mesh of the AeroBench benchmark (downloaded on first use, GPL-3.0).

MuJoCo renders offscreen through GLFW here (EGL segfaults on some drivers); any working MUJOCO_GL backend will
do. The Hyfydy renderings of Chapter 3 come from the chapter's paper.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "figures")

NAVIGATION = [("SafetyPointGoal1-v0", "PointGoal1"), ("SafetyPointPush1-v0", "PointPush1"),
              ("SafetyCarButton1-v0", "CarButton1"), ("SafetyRacecarCircle1-v0", "RacecarCircle1")]
VELOCITY = [("SafetyAntVelocity-v1", "Ant"), ("SafetyHalfCheetahVelocity-v1", "HalfCheetah"),
            ("SafetyHopperVelocity-v1", "Hopper"), ("SafetyHumanoidVelocity-v1", "Humanoid")]


def render_one(task, out, size=640, seed=3):
    """Render one task after a reset and save the frame as .npy. Run in its own process: creating several
    MuJoCo GL contexts in one process segfaults with some drivers."""
    from envs.safety import _import_safety_gymnasium, _ndarray_dataclass_defaults

    sg = _import_safety_gymnasium()
    kwargs = dict(render_mode="rgb_array", width=size, height=size)
    if task in dict(NAVIGATION):
        kwargs["camera_name"] = "fixedfar"
    with _ndarray_dataclass_defaults():
        env = sg.make(task, **kwargs)
    env.reset(seed=seed)
    task_obj = getattr(env.unwrapped, "task", None)
    if task_obj is not None and hasattr(task_obj, "render_conf"):
        task_obj.render_conf.lidar_markers = False  # no lidar halo around the agent
    if task in dict(VELOCITY):  # let the body settle on the floor
        for _ in range(10):
            env.step(np.zeros(env.action_space.shape))
    img = env.render()
    if task in dict(NAVIGATION):  # drop the sky above the arena
        img = img[int(0.2 * size):]
    np.save(out, img)


def render_safety_gym():
    import subprocess
    import tempfile

    frames = {}
    with tempfile.TemporaryDirectory() as tmp:
        for task, name in NAVIGATION + VELOCITY:
            out = os.path.join(tmp, name + ".npy")
            for _ in range(5):  # the GLFW context segfaults now and then; a fresh process usually works
                if subprocess.run([sys.executable, os.path.abspath(__file__), "--render-one", task, out]).returncode == 0:
                    break
            else:
                raise RuntimeError(f"rendering {task} failed five times")
            frames[name] = np.load(out)
    return frames


def safety_gym_figure(frames):
    import matplotlib.pyplot as plt

    names = [n for _, n in NAVIGATION] + [n for _, n in VELOCITY]
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.4))
    for ax, name in zip(axes.flat, names):
        img = frames[name]
        h, w = img.shape[:2]
        side = min(h, w)  # center square crop, so all panels have one size
        top, left = (h - side) // 2, (w - side) // 2
        ax.imshow(img[top:top + side, left:left + side])
        ax.set_title(name, fontsize=9, family="monospace" if name in dict(NAVIGATION).values() else None)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    out = os.path.join(OUT, "safety_gym_tasks.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


F16_MESH_URL = ("https://raw.githubusercontent.com/stanleybak/AeroBenchVVPython/master/"
                "code/aerobench/visualize/f-16.mat")


def f16_mesh():
    """The F-16 surface mesh of the AeroBench benchmark (S. Bak et al., GPL-3.0), downloaded once into
    ~/.cache. Returns the triangles as an array of shape (faces, 3, 3), x forward, z up."""
    import urllib.request

    from scipy.io import loadmat

    path = os.path.join(os.path.expanduser("~"), ".cache", "thesis-renders", "f-16.mat")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(F16_MESH_URL, path)
    data = loadmat(path)
    return np.asarray(data["V"], float)[np.asarray(data["F"]) - 1]


def f16_image(pitch=0.15, dpi=400):
    """Render the F-16 mesh with Lambert shading, nose up by `pitch` (rad), as an RGBA array cropped to
    the aircraft."""
    import io

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tri = f16_mesh()
    c, s = np.cos(pitch), np.sin(pitch)
    tri = tri @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T  # rotation about the wing axis, nose up
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    shade = 0.35 + 0.65 * np.abs(n @ light)
    colors = np.clip(np.array([0.62, 0.66, 0.70])[None, :] * shade[:, None], 0, 1)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors="none", linewidths=0))
    r = 8.5
    ax.set(xlim=(-r, r), ylim=(-r, r), zlim=(-r, r))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=15, azim=-115)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, transparent=True)
    plt.close(fig)
    buf.seek(0)
    img = plt.imread(buf)
    rows, cols = np.nonzero(img[..., 3] > 0)
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def stabilize_avoid_figure():
    import jax
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    sys.modules.setdefault("jax.config", jax.config)
    from efppo.task.dbint import DbInt
    from efppo.task.f16 import F16GCASFloorCeil

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8})
    fig, (a, b) = plt.subplots(2, 1, figsize=(2.0, 4.3))
    unsafe = dict(facecolor="0.85", edgecolor="none")
    goal = dict(facecolor="#2a9d8f", alpha=0.35, edgecolor="none")

    # double integrator: state (p, v), constraints |p| <= 1, |v| <= 1, goal |p - 0.75| <= 0.1
    task = DbInt()
    a.add_patch(Rectangle((-1.5, -1.5), 3.0, 3.0, **unsafe))
    a.add_patch(Rectangle((-1.0, -1.0), 2.0, 2.0, facecolor="white", edgecolor="0.4", lw=0.6))
    v = np.linspace(-1, 1, 200)
    right = 1 - np.maximum(v, 0) ** 2 / 2
    left = np.minimum(v, 0) ** 2 / 2 - 1
    a.plot(right, v, color="0.4", lw=0.6, ls="--")
    a.plot(left, v, color="0.4", lw=0.6, ls="--")
    a.add_patch(Rectangle((task.goal_x - task.goal_r, -1.0), 2 * task.goal_r, 2.0, **goal))
    x0 = np.asarray(task.get_x0_eval())
    a.plot(x0[:, 0], x0[:, 1], "k.", ms=3)
    a.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), xlabel="position $p$", ylabel="velocity $v$",
          title="Double integrator")

    # F16: pitch theta and altitude h of the 17-dimensional state; floor 0 ft, ceiling 1000 ft,
    # pitch within 0.95 pi/2, goal altitude 50 to 150 ft
    task = F16GCASFloorCeil()
    halfpi = 0.95 * np.pi / 2
    xlim, ylim = (-np.pi / 2, np.pi / 2), (-50.0, 1100.0)
    b.add_patch(Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0], **unsafe))
    b.add_patch(Rectangle((-halfpi, 0.0), 2 * halfpi, 1000.0, facecolor="white", edgecolor="0.4", lw=0.6))
    b.add_patch(Rectangle((-halfpi, task.goal_h_min), 2 * halfpi, task.goal_h_max - task.goal_h_min, **goal))
    x0 = np.asarray(task.get_x0_eval())
    th, h = task.get2d_idxs()
    b.plot(x0[:, th], x0[:, h], "k.", ms=2)
    b.set(xlim=xlim, ylim=ylim, xlabel=r"pitch $\theta$ (rad)", ylabel="altitude $h$ (ft)")
    b.set_title("F16", pad=40)  # room above the panel for the aircraft

    fig.tight_layout(pad=0.3, h_pad=2.0)
    fig.align_ylabels([a, b])  # both y labels in one column (the panels share their width and edges)
    box = b.get_position()  # the aircraft between the F16 title and its panel
    plane = fig.add_axes([box.x0, box.y1 + 0.012, box.width, 0.072])
    plane.imshow(f16_image(), interpolation="none")  # embed at full resolution, not resampled to the figure dpi
    plane.axis("off")
    out = os.path.join(OUT, "stabilize_avoid_tasks.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--render-one":
        render_one(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "--out":
        OUT = os.path.abspath(sys.argv[2])
    os.makedirs(OUT, exist_ok=True)
    safety_gym_figure(render_safety_gym())
    stabilize_avoid_figure()
