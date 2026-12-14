"""Cycles device selection from the v1 orbit helper."""


def gpu(bpy):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devices = [d for d in prefs.devices if d.type == backend]
            if devices:
                for d in prefs.devices:
                    d.use = d.type == backend
                return dict(backend=backend, devices=[d.name for d in devices])
        except (TypeError, RuntimeError):
            pass
    raise RuntimeError("Aucun GPU Cycles OptiX/CUDA disponible")
