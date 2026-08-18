# Hardware setup checklist

## Piper

The release includes the Piper SDK source under `vendor/piper_sdk/` and the
`python-can` source under `vendor/python_can/`. The rollout scripts add both
directories automatically, so no separate Piper SDK installation is needed:

```bash
PYTHONPATH="$PWD/vendor/piper_sdk:$PWD/vendor/python_can" \
python -c "from piper_sdk import C_PiperInterface_V2; import can; print('bundled Piper SDK: OK')"
ip link show can0
```

The bundled SDK is selected first. To use a different SDK build, set
`TACO_PIPER_SDK_DIR` to a directory containing `piper_sdk/`; set
`TACO_PYTHON_CAN_DIR` similarly if a different `python-can` package is needed.
The SDK still requires the system CAN support and the robot's matching firmware.

For a machine with one USB-to-CAN adapter, install the system tools and activate
the interface at Piper's `1 Mbit/s` bitrate:

```bash
sudo apt update
sudo apt install can-utils ethtool iproute2
bash vendor/piper_sdk/piper_sdk/can_activate.sh can0 1000000
ip -details link show can0
```

The activation script uses `sudo` and may rename/reset a CAN interface. Review
`vendor/piper_sdk/asserts/can_config.MD` first on machines with multiple CAN
adapters. Never connect or enable the arm without an accessible emergency stop.

The rollout supports SDKs exposing either `EnablePiper()` or the newer
`EnableArm(7, 0x02)` API. Configure CAN according to the Piper hardware guide;
the script does not configure or reconfigure CAN automatically.

## Cameras

The policy expects two RGB camera streams at approximately `640x480`:

- `front`
- `wrist`

Use explicit device paths if automatic V4L2 detection selects the wrong camera.
Do not select an Xense UVC node as a normal RGB camera.

## Xense

Install the vendor Xense SDK separately and verify that this works:

```bash
python -c "from xensesdk import Sensor; print('xensesdk: OK')"
```

If the package is only available in the SDK virtual environment, pass the SDK
root to B1 with `--xense-sdk-dir /path/to/xensesdk`. The release wrapper uses
`Sensor.OutputType.Rectify` and expects calibrated `HxWx3` BGR frames.

On Ubuntu, apply the vendor USB/udev permissions before using the sensors. The
vendor installation and USB permissions are machine-specific and are therefore
not bundled with the checkpoints.
