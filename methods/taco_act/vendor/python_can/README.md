# Bundled python-can

This directory contains the `can` package from python-can 4.6.1. It is bundled
so the Piper rollout can import the SocketCAN backend without a separate
`python-can` installation.

- Upstream: https://github.com/hardbyte/python-can
- License: GNU Lesser General Public License v3; see `LICENSE.txt`

The rollout scripts prepend this directory to `sys.path`. Set
`TACO_PYTHON_CAN_DIR` to a different directory containing `can/` to override
the bundled copy.
