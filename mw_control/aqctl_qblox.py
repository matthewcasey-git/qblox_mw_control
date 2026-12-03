import argparse

from sipyco.pc_rpc import simple_server_loop

from .qblox_main import QBLOX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="::1")
    parser.add_argument("--port", type=int, default=4000)
    parser.add_argument(
        "--ip",
        default="10.255.6.240"
    )
    args = parser.parse_args()

    # Created ONCE when the controller starts
    qblox = QBLOX("dmgr", args.ip, connect_cluster=True)

    try:
        simple_server_loop(
            {"qblox": qblox},
            args.bind,
            args.port
        )
    finally:
        qblox.close()


if __name__ == "__main__":
    main()