from ndscan.experiment import *
from artiq.experiment import *
import numpy as np
from oitg.fitting import lorentzian
from comet.projects.qblox.experiments.templates.probe_qblox import ProbeQBlox
from ndscan.experiment import (Annotation, CustomAnalysis, ExpFragment,
    FloatChannel, FloatParam, IntParam, make_fragment_scan_exp, OnlineFit,
    OpaqueChannel, RestartKernelTransitoryError,BoolParam)
import logging
logger = logging.getLogger(__name__)

class QBLOX_Pulses(ExpFragment):

        def build_fragment(self):
                
                """ Example Experiment to Generate a Pulse out of the qcm. There is no triggering built into this.

                """

                self.setattr_device("core")
                        
                self.setattr_device("qblox")

                self.setattr_param(
                        "frequency",
                        FloatParam,
                        "Frequency",
                        default=10*MHz,
                        unit="MHz")
                
                self.setattr_param(
                        "y_scale_car",
                        FloatParam,
                        "MW ASF",
                        default = 1.0)

                self.setattr_param(
                        "num_pulses",
                        IntParam,
                        "Number of Pulses",
                        default = 1)

                self.setattr_param(
                        "pulse_duration",
                        FloatParam,
                        "Pulse Duration (s)",
                        default = 1e-6)


        def host_setup(self):
                print(self.qblox.ping())

        @kernel
        def define_main(self):
                self.qblox.reset_seq_prog()
                self.qblox.set_label("MAIN")
                self.qblox.set_pulse_duration(pulse_duration=self.pulse_duration.get())
                self.qblox.set_frequency(frequency=self.frequency.get())
                self.qblox.set_amplitude(self.y_scale_car.get())
                self.qblox.mw_pulses(num_pulses=self.num_pulses.get())

        @kernel
        def arm_qblox(self):
                # Run sequence - arms and begins the sequencer.
                # We dont wait any external triggering here. This begins right away.
                self.qblox.compile_sequence(log_code=True, qcm_index=2, sequencer=5, simplify_code=True, execute_sequencer=True)

        @kernel
        def device_setup(self):
                #self.super_device_setup()
                logger.info("Updating qblox")
                self.upload_to_qblox()

        @kernel
        def reset_program(self):
                self.qblox.reset_seq_prog()

        @kernel
        def upload_to_qblox(self):
                self.reset_program()
                self.define_main()
                self.arm_qblox()


ScanOutputTone = make_fragment_scan_exp(QBLOX_Pulses)
