""" This may not be able to go directly into oxart devices"""

import argparse
import json
import logging
import time

import influxdb
import sipyco.common_args as sca
from comet.devices.utils import get_device_db
from sipyco.pc_rpc import Client

logger = logging.getLogger(__name__)

def get_argparser():
    parser = argparse.ArgumentParser(
        description="Qblox",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-pt", "--poll-time",
                        default=1,
                        type=int,
                        help="time between temperature logs (s)")
    parser.add_argument("-db", "--database",
                        default="comet",
                        help="influxdb database to log to")
    parser.add_argument("-m", "--master",
                        default="10.255.6.130",
                        help="address of ARTIQ master PC")
    parser.add_argument("-ho", "--host",
                        help="host ip address; default gets from device_db")
    parser.add_argument("-p", "--port",
                        help="port on ARTIQ master PC; default gets from device_db")
    sca.verbosity_args(parser)

    return parser


def main():
    args = get_argparser().parse_args()
    sca.init_logger_from_args(args)

    devices = get_device_db(args.master)
    port = args.port
    if port is None:
        port = devices["qblox"]["port"]
    host = args.host
    if host is None:
        host = devices["qblox"]["host"]

    while True:
        time.sleep(args.poll_time)
        with open("/home/ion/share/secrets/secret.json", "r") as f:
            secret = json.load(f)["influxdb"]

        try:
            influx = influxdb.InfluxDBClient(
                host=secret["host"],
                database=args.database,
                username=secret["username"],
                password=secret["password"])

            qblox_device = Client(host, int(port), "qblox")

            try:
                assert qblox_device.ping(), "Cannot connect to device"
                temperatures = qblox_device.get_temperatures()
            finally:
                qblox_device.close_rpc()

            # print(temperatures, flush=True)
            influx.write_points([{
                            "measurement": "qblox",
                            "fields": temperatures
                            }])

        except RuntimeError as err:
            logger.warning(err)
        finally:
            influx.close()


if __name__ == "__main__":
    main()