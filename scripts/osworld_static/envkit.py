"""OSWorld KVM worker, isolated from the agent and restarted for each task."""

import io, os, time, json, hashlib
from pathlib import Path
from PIL import Image
from desktop_env.desktop_env import DesktopEnv
from desktop_env.providers.docker.provider import DockerProvider

HOME = Path.cwd()
IMAGE = "sha256:fe8d9a5e5ad6c593d059887ea2c790481b3f32dd42fa961f2441cdbbe2c70cf4"
os.environ.update(OSWORLD_DOCKER_LOCAL_IMAGE=IMAGE, OSWORLD_DOCKER_NETWORK="user")


def make_env():
    assert (
        Path("/dev/kvm").exists()
        and (HOME / "Ubuntu.qcow2").stat().st_size == 24460197888
    )
    # Use official provider. Change resource sizes and bind forwarded ports to loopback only.
    create = DockerProvider._create_container

    def local(self, **kw):
        kw["ports"] = {k: ("127.0.0.1", v) for k, v in kw["ports"].items()}
        kw["environment"].update(CPU_CORES="4", RAM_SIZE="8G")
        assert "/dev/kvm" in kw["devices"]
        return create(self, **kw)

    DockerProvider._create_container = local
    try:
        return DesktopEnv(
            provider_name="docker",
            path_to_vm=str(HOME / "Ubuntu.qcow2"),
            action_space="pyautogui",
            cache_dir=str(HOME / "cache"),
            screen_size=(1920, 1080),
            headless=True,
            require_a11y_tree=False,
            require_terminal=False,
            enable_proxy=False,
            server_update="auto",
            suppress_update_popups=True,
        )
    finally:
        DockerProvider._create_container = create


def frame_info(b):
    im = Image.open(io.BytesIO(b))
    im.load()
    assert im.size == (1920, 1080), im.size
    assert max(im.convert("L").getextrema()) > 20
    return dict(
        size=im.size,
        colors=im.convert("L").getextrema(),
        sha256=hashlib.sha256(b).hexdigest(),
    )


def stats(env):
    d = env.provider.container
    assert d.image.id == IMAGE
    processes = d.top()["Processes"]
    qemu = next(" ".join(x) for x in processes if "qemu-system-" in " ".join(x))
    assert "-m 8G" in qemu and "-smp 4" in qemu
    return dict(
        image=d.image.id,
        kvm="accel=kvm" in qemu or "-enable-kvm" in qemu or "-accel kvm" in qemu,
        server=env.server_info.get("status"),
        cpu=env.provider.environment.get("CPU_CORES"),
        ram="8G",
    )


if __name__ == "__main__":
    before = time.monotonic()
    e = make_env()
    try:
        print(stats(e), flush=True)
        data = e.reset()["screenshot"]
        print(frame_info(data), round(time.monotonic() - before, 2), flush=True)
        Path("probe.png").write_bytes(data)
        for i in range(5):
            t = time.monotonic()
            frame_info(e.controller.get_screenshot())
            print("screenshot ms", round((time.monotonic() - t) * 1000))
        r = e.controller.execute_python_command(
            "pyautogui.moveTo(540, 333);print(tuple(pyautogui.position()))"
        )
        assert "540, 333" in str(r)
        print("mouse ok")
    finally:
        e.close()
