import math

from scipy import signal


# Waveform dictionary (data will hold the samples and index will be used to select the waveforms in the instrument).
def get_waveforms(waveform_length: int):
    return {
        "gaussian": {
            "data": signal.windows.gaussian(
                waveform_length, std=0.12 * waveform_length
            ).tolist(),
            "index": 0,
        },
        "sine": {
            "data": [
                math.sin((2 * math.pi / waveform_length) * i)
                for i in range(waveform_length)
            ],
            "index": 1,
        },
        "sawtooth": {
            "data": [(1.0 / (waveform_length)) * i for i in range(waveform_length)],
            "index": 2,
        },
        "flat": {
            "data": [1.0 for i in range(waveform_length)],
            "index": 3,
        },
        # "ramp_up": {"data": [math.sin((2*math.pi / waveform_length) * i)**2 for i in range(math.floor(waveform_length/4))], "index": 4,
        # },
        # "ramp_down": {"data": [math.sin((2*math.pi / waveform_length) * i)**2 for i in range(math.floor(waveform_length/4), math.floor(waveform_length/2))], "index": 5,
        # },
    }


def get_ramping_waveforms(waveform_length: int):
    return {
        "ramp_up": {
            "data": [
                math.sin((2 * math.pi / waveform_length) * i) ** 2
                for i in range(math.floor(waveform_length / 4))
            ],
            "index": 0,
        },
        "ramp_down": {
            "data": [
                math.sin((2 * math.pi / waveform_length) * i) ** 2
                for i in range(
                    math.floor(waveform_length / 4), math.floor(waveform_length / 2)
                )
            ],
            "index": 1,
        },
    }
