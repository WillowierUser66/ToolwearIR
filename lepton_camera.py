"""
Lepton (PureThermal) camera access for Windows and Linux / Raspberry Pi.

    camera = open_camera(on_frame)   # None if no PureThermal is connected
    camera.start()                   # on_frame(frame, width, height) is called per frame
    camera.ping()                    # True if the camera answers (reopens it after a replug)
    camera.set_gain_mode("LOW")      # "HIGH" = -10..140 °C, "LOW" = -10..400 °C (Lepton 3.5)
    camera.info                      # {"board", "part", "serial", ...} as reported by the camera
    camera.stop()

`frame` is a 16-bit buffer of temperatures in centikelvin (TLinear output), h x w.

Backends
- Windows: FLIR LeptonUVC + ManagedIR16Filters .NET DLLs (x64/ or x86/) via pythonnet.
- Linux:   frames through V4L2 (OpenCV, Y16 format); camera commands through the
           uvcvideo driver's extension-unit ioctl, so no extra libraries are needed.
"""
import ctypes
import os
import platform
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE_NAME_PREFIX = "PureThermal"

# FLIR part numbers reported by the camera -> model name.
# 500-0771-01 verified against this project's camera. Unknown part numbers fall back
# to the sensor family implied by the frame size, and the P/N is still shown.
KNOWN_LEPTON_PARTS = {
    "500-0771-01": "Lepton 3.5",
}
LEPTON_FAMILY_BY_RES = {(160, 120): "Lepton 3.x", (80, 60): "Lepton 1.x / 2.x"}
GAIN_MODES = ("HIGH", "LOW", "AUTO")  # Lepton enum order: 0, 1, 2


def describe_camera(info, resolution=None):
    """-> (model, details) for display, e.g. ("Lepton 3.5", "P/N … · S/N … · PureThermal …")."""
    model = KNOWN_LEPTON_PARTS.get(info.get("part"))
    if model is None:
        model = LEPTON_FAMILY_BY_RES.get(resolution, "Lepton (model not reported)")
        if info.get("radiometric"):
            model += " (radiometric)"
    details = []
    if "part" in info:
        details.append(f"P/N {info['part']}")
    if "serial" in info:
        details.append(f"S/N {info['serial']}")
    if "board" in info:
        details.append(info["board"])
    return model, "  ·  ".join(details)


def open_camera(on_frame):
    """Open the first PureThermal camera with the backend for this OS, or return None."""
    backend = WindowsLeptonCamera if sys.platform == "win32" else LinuxLeptonCamera
    return backend.open(on_frame)


def camera_thread_init():
    """Call at the start of any thread that will talk to the camera (COM on Windows)."""
    if sys.platform == "win32":
        from comtypes import CoInitialize
        CoInitialize()


def _decode_part_number(raw_bytes):
    return bytes(b & 0xFF for b in raw_bytes).split(b"\x00")[0].decode("ascii", "replace").strip()


class LeptonCamera:
    """Common interface; see the module docstring."""

    def __init__(self, on_frame):
        self.on_frame = on_frame
        self.info = {}
        self.lock = threading.Lock()   # serialises camera commands across threads
        self.needs_restart = False     # set by ping() after reopening a replugged camera

    def start(self): raise NotImplementedError
    def stop(self): raise NotImplementedError
    def ping(self): raise NotImplementedError
    def set_gain_mode(self, name): raise NotImplementedError

    def restart_stream(self):
        self.stop()
        self.start()
        self.needs_restart = False


# --------------------------------------------------------------------------- Windows
class WindowsLeptonCamera(LeptonCamera):
    _sdk = None  # (CCI, IR16Capture, NewBytesFrameEvent), loaded once

    @classmethod
    def _load_sdk(cls):
        if cls._sdk is None:
            camera_thread_init()
            bits, _ = platform.architecture()
            sys.path.append(os.path.join(HERE, "x64" if bits == "64bit" else "x86"))
            import clr  # pythonnet
            clr.AddReference("LeptonUVC")
            clr.AddReference("ManagedIR16Filters")
            from Lepton import CCI
            from IR16Filters import IR16Capture, NewBytesFrameEvent
            cls._sdk = (CCI, IR16Capture, NewBytesFrameEvent)
        return cls._sdk

    @classmethod
    def _find_device(cls):
        CCI = cls._load_sdk()[0]
        return next((d for d in CCI.GetDevices() if d.Name.startswith(DEVICE_NAME_PREFIX)), None)

    @classmethod
    def open(cls, on_frame):
        dev = cls._find_device()
        if dev is None:
            return None
        cam = cls(on_frame)
        cam._lep = dev.Open()
        cam._capture = None
        cam.info = cam._read_info(dev)
        return cam

    def _read_info(self, dev):
        info = {"board": dev.Name}
        try:
            part = _decode_part_number(self._lep.oem.GetFlirPartNumber().value)
            if part:
                info["part"] = part
        except Exception:
            pass
        try:
            info["serial"] = int(self._lep.sys.GetFlirSerialNumber())
        except Exception:
            pass
        try:
            self._lep.rad.GetTLinearEnableState()  # only radiometric Leptons support TLinear
            info["radiometric"] = True
        except Exception:
            pass
        return info

    def start(self):
        _, IR16Capture, NewBytesFrameEvent = self._load_sdk()
        self._callback = NewBytesFrameEvent(lambda f, w, h: self.on_frame(f, w, h))  # keep a ref
        self._capture = IR16Capture()
        self._capture.SetupGraphWithBytesCallback(self._callback)
        self._capture.RunGraph()

    def stop(self):
        if self._capture is not None:
            try:
                self._capture.StopGraph()
            except Exception as e:
                print("Error stopping capture:", e)
            self._capture = None

    def ping(self):
        if not self.lock.acquire(timeout=1):
            return False
        try:
            self._lep.sys.GetCameraUpTime()
            return True
        except Exception:
            # The handle goes stale after an unplug/replug: try to reopen the camera.
            try:
                dev = self._find_device()
                if dev is None:
                    return False
                lep = dev.Open()
                lep.sys.GetCameraUpTime()
                self._lep = lep
                self.needs_restart = True  # the old video graph is dead too
                return True
            except Exception:
                return False
        finally:
            self.lock.release()

    def set_gain_mode(self, name):
        CCI = self._load_sdk()[0]
        if not self.lock.acquire(timeout=2):
            raise TimeoutError("camera busy or not responding")
        try:
            self._lep.sys.SetGainMode(getattr(CCI.Sys.GainMode, name))
            return str(self._lep.sys.GetGainMode())
        finally:
            self.lock.release()


# --------------------------------------------------------------------------- Linux / Raspberry Pi
class _UvcXuControlQuery(ctypes.Structure):
    # struct uvc_xu_control_query from <linux/uvcvideo.h>
    _fields_ = [("unit", ctypes.c_uint8),
                ("selector", ctypes.c_uint8),
                ("query", ctypes.c_uint8),
                ("size", ctypes.c_uint16),
                ("data", ctypes.POINTER(ctypes.c_uint8))]


def _iowr(type_char, nr, size):
    return (3 << 30) | (size << 16) | (ord(type_char) << 8) | nr


UVCIOC_CTRL_QUERY = _iowr("u", 0x21, ctypes.sizeof(_UvcXuControlQuery))  # 0xC0107521 on 64-bit
UVC_SET_CUR, UVC_GET_CUR = 0x01, 0x81

# The PureThermal firmware exposes each Lepton CCI module as a UVC extension unit.
# Lepton module id (bits 8-11 of a command id) -> extension unit id.
_LEPTON_MODULE_UNIT = {0x1: 3,   # AGC
                       0x8: 4,   # OEM
                       0xE: 5,   # RAD
                       0x2: 6,   # SYS
                       0x3: 7}   # VID
# Lepton CCI command ids (Lepton software IDD) used here
CID_SYS_FLIR_SERIAL = 0x0208   # 8 bytes, uint64
CID_SYS_UPTIME      = 0x020C   # 4 bytes, ms
CID_SYS_GAIN_MODE   = 0x0248   # 4 bytes, enum HIGH=0 LOW=1 AUTO=2
CID_OEM_PART_NUMBER = 0x481C   # 32 bytes, ASCII


class LinuxLeptonCamera(LeptonCamera):
    SYSFS = "/sys/class/video4linux"

    @classmethod
    def _find_device(cls):
        """-> (/dev/videoN, card name) for the PureThermal's capture node, or None."""
        if not os.path.isdir(cls.SYSFS):
            return None
        for entry in sorted(os.listdir(cls.SYSFS), key=lambda e: int("".join(filter(str.isdigit, e)) or 0)):
            try:
                with open(os.path.join(cls.SYSFS, entry, "name")) as f:
                    name = f.read().strip()
                index_path = os.path.join(cls.SYSFS, entry, "index")
                index = open(index_path).read().strip() if os.path.exists(index_path) else "0"
            except OSError:
                continue
            if DEVICE_NAME_PREFIX in name and index == "0":  # index 0 = video, others = metadata
                return "/dev/" + entry, name
        return None

    @classmethod
    def open(cls, on_frame):
        found = cls._find_device()
        if found is None:
            return None
        cam = cls(on_frame)
        cam.dev_path, card = found
        cam._fd = None
        cam._running = False
        cam._thread = None
        # V4L2 card names look like "PureThermal (fw:v1.3.0): PureThermal (fw:v1.3.0)"
        cam.info = {"board": card.split(": ")[0]}
        cam.info.update(cam._read_info())
        return cam

    # ---- camera commands through the uvcvideo extension-unit ioctl
    def _xu_query(self, cid, query, buf):
        import fcntl
        if self._fd is None:
            self._fd = os.open(self.dev_path, os.O_RDWR | os.O_NONBLOCK)
        data = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        q = _UvcXuControlQuery(unit=_LEPTON_MODULE_UNIT[(cid >> 8) & 0xF],
                               selector=((cid & 0xFF) >> 2) + 1,
                               query=query, size=len(buf),
                               data=ctypes.cast(data, ctypes.POINTER(ctypes.c_uint8)))
        try:
            fcntl.ioctl(self._fd, UVCIOC_CTRL_QUERY, q)
        except OSError:
            self._close_fd()
            raise

    def _get(self, cid, size):
        buf = bytearray(size)
        self._xu_query(cid, UVC_GET_CUR, buf)
        return bytes(buf)

    def _set(self, cid, payload):
        self._xu_query(cid, UVC_SET_CUR, bytearray(payload))

    def _close_fd(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def _read_info(self):
        info = {}
        with self.lock:
            try:
                part = _decode_part_number(self._get(CID_OEM_PART_NUMBER, 32))
                if part:
                    info["part"] = part
            except OSError:
                pass
            try:
                info["serial"] = int.from_bytes(self._get(CID_SYS_FLIR_SERIAL, 8), "little")
            except OSError:
                pass
        return info

    def ping(self):
        if not self.lock.acquire(timeout=1):
            return False
        try:
            self._get(CID_SYS_UPTIME, 4)
            return True
        except OSError:
            # After a replug the camera may come back as a different /dev/videoN.
            found = self._find_device()
            if found is None:
                return False
            self.dev_path = found[0]
            try:
                self._get(CID_SYS_UPTIME, 4)
                return True  # the capture thread reopens the new path by itself
            except OSError:
                return False
        finally:
            self.lock.release()

    def set_gain_mode(self, name):
        if not self.lock.acquire(timeout=2):
            raise TimeoutError("camera busy or not responding")
        try:
            self._set(CID_SYS_GAIN_MODE, GAIN_MODES.index(name).to_bytes(4, "little"))
            value = int.from_bytes(self._get(CID_SYS_GAIN_MODE, 4), "little")
            return GAIN_MODES[value] if value < len(GAIN_MODES) else str(value)
        finally:
            self.lock.release()

    # ---- frames through V4L2
    def _open_capture(self):
        import cv2
        cap = cv2.VideoCapture(self.dev_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # keep raw 16-bit values
        return cap

    @staticmethod
    def _to_y16(frame):
        """Normalise what OpenCV returns for Y16 into an (h, w) uint16 array, or None."""
        a = np.asarray(frame)
        if a.dtype == np.uint16 and a.ndim == 2:
            img = a
        elif a.dtype == np.uint8 and a.size % 2 == 0:
            flat = np.ascontiguousarray(a).reshape(-1).view(np.uint16)
            for h, w in ((120, 160), (122, 160), (60, 80), (63, 80)):
                if flat.size == h * w:
                    img = flat.reshape(h, w)
                    break
            else:
                return None
        else:
            return None
        if img.shape in ((122, 160), (63, 80)):  # drop telemetry rows if enabled
            img = img[:-(img.shape[0] - (120 if img.shape[1] == 160 else 60))]
        return np.ascontiguousarray(img)

    def _capture_loop(self):
        cap, warned = None, False
        while self._running:
            if cap is None:
                cap = self._open_capture()
                if cap is None:
                    time.sleep(1.0)
                    continue
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            img = self._to_y16(frame)
            if img is None:
                if not warned:
                    print(f"Unexpected frame format from {self.dev_path}: "
                          f"shape {np.shape(frame)}, dtype {np.asarray(frame).dtype}")
                    warned = True
                continue
            h, w = img.shape
            self.on_frame(img, w, h)
        if cap is not None:
            cap.release()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="lepton-capture", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        self._close_fd()
