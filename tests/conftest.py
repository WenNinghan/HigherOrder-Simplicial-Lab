"""Pytest session configuration for HigherOrder-Simplicial-Lab."""

from __future__ import annotations

import platform
import sys
import threading


def pytest_configure(config) -> None:  # noqa: ARG001
    """Guard against stalled Windows WMI queries during CPython 3.13 platform.machine() calls.

    Leaves ``platform._wmi`` untouched on non-Windows platforms and on healthy Windows hosts;
    only disables WMI fallback if a bounded probe times out.
    """
    if sys.platform != "win32":
        return
    wmi_mod = getattr(platform, "_wmi", None)
    if wmi_mod is None:
        return
    responded = threading.Event()

    def _probe_wmi() -> None:
        try:
            wmi_mod.exec_query("SELECT Caption FROM Win32_OperatingSystem")
        except OSError:
            pass
        finally:
            responded.set()

    probe = threading.Thread(target=_probe_wmi, daemon=True)
    probe.start()
    if not responded.wait(timeout=1.5):
        platform._wmi = None
