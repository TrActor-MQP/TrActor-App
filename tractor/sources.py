# Author: Delia Jasper
# Updated: 2026-11-11

"""Where raw data comes from: one interface, several plug-ins.

All hardware data reaches the desktop app over USB-C from the master anchor.
The calibration and tracking code never talk to USB directly. They ask a
``DataSource`` for survey samples or range records, so the same code runs on:

    * ``UsbSource``    - the real master anchor (stub until the USB message
                         byte layouts are fixed in TRA-CB-05),

"""

from __future__ import annotations
from typing import Iterator, Protocol
import serial

from tractor.constants import EXPECTED_CAL_BYTES, EXPECTED_RANGE_BYTES
from tractor.types import AnchorCalRaw, AnchorMessage, TrackerReport

class DataSource(Protocol):
    """Anything that can supply raw calibration survey samples or range records.

    Interface used to define all types of DataSources. Not used directly. Implemented
    by UsbSource, the main source of measurement data.
    """

    def cal_samples(self) -> Iterator[AnchorCalRaw]:
        """Raw anchor-to-anchor exchanges from one calibration survey.

        Should yield every AnchorCalRaw of ONE survey, then stop, so the
        caller can collect them all with ``list(...)`` and calibrate.
        """
        ...

    def range_records(self) -> Iterator[TrackerReport]:
        """Raw tracking records, one per wearable per superframe, in time order.

        For a live source this never ends on its own (it yields records as
        they arrive). Records from different wearables can be interleaved.
        """
        ...

# This part talks to the firmware, likely individual methods for handling each packet type,
# saving each entry into a log of either calibration samples or range records.
# TODO: USB IMPLEMENTATION SHOULD GO HERE
class UsbSource:
    # TODO: Fix after talking to chase
    def __init__(self, portName: str, baudrate: int):
        self.portName = portName
        self.baudrate = baudrate # TODO: confirm with chase
        self.ser = serial.Serial()

    
    
    def openPort(self):
        self.ser.port = self.portName
        self.ser.baudrate = self.baudrate
        self.ser.timeout = 1
        self.ser.open()

    def closePort(self):
        self.ser.close()
    
    def readCalibration(self) -> None: #-> AnchorCalRaw:
        rawMessage = self.ser.read(EXPECTED_CAL_BYTES)
        pass 

    def readWearableLocation(self) -> TrackerReport | None:
        rawMessage = self.ser.read(EXPECTED_RANGE_BYTES)

        if len(rawMessage) == EXPECTED_RANGE_BYTES:

            header = rawMessage[0:10]
            wearableID = int.from_bytes(rawMessage[7:9], byteorder='little')   # Source Address

            ma = AnchorMessage(int.from_bytes(rawMessage[10:12], byteorder='little'),   # Address
                                int.from_bytes(rawMessage[12:16], byteorder='little'),  # Tround1
                                int.from_bytes(rawMessage[16:20], byteorder='little'),  # Treply1
                                int.from_bytes(rawMessage[20:22], byteorder='little'))  # Timesync

            a1 = AnchorMessage(int.from_bytes(rawMessage[22:24], byteorder='little'),
                                int.from_bytes(rawMessage[24:28], byteorder='little'),
                                int.from_bytes(rawMessage[28:32], byteorder='little'),
                                int.from_bytes(rawMessage[32:34], byteorder='little'))

            a2 = AnchorMessage(int.from_bytes(rawMessage[34:36], byteorder='little'),
                                int.from_bytes(rawMessage[36:40], byteorder='little'),
                                int.from_bytes(rawMessage[40:44], byteorder='little'),
                                int.from_bytes(rawMessage[44:46], byteorder='little'))

            a3 = AnchorMessage(int.from_bytes(rawMessage[46:48], byteorder='little'),
                                int.from_bytes(rawMessage[48:52], byteorder='little'),
                                int.from_bytes(rawMessage[52:56], byteorder='little'),
                                int.from_bytes(rawMessage[56:58], byteorder='little'))

            accelX = int.from_bytes(rawMessage[58:60], byteorder='little', signed=True)
            accelZ = int.from_bytes(rawMessage[60:62], byteorder='little', signed=True)
            gyroY = int.from_bytes(rawMessage[62:64], byteorder='little', signed=True)

            mag = (int.from_bytes(rawMessage[64:66], byteorder='little', signed=True),
                int.from_bytes(rawMessage[66:68], byteorder='little', signed=True),
                int.from_bytes(rawMessage[68:70], byteorder='little', signed=True))

            battery = rawMessage[70]

            retval = TrackerReport(wearableID, (ma, a1, a2, a3), (accelX, accelZ, gyroY), mag, battery)
        else:
            retval = None

        return retval
    
    # some implementation of pyserial

