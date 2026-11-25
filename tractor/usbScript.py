# Author: Delia Jasper
# Updated: 2026-11-11

import config
import serial

from tractor.types import AnchorCalRaw, AnchorMessage, TrackerReport


class usbScripts():

    def __init__(self, portName: str, bauderate: int):
        self.portName = portName
        self.bauderate = bauderate # TODO: confirm with chase
        self.ser = serial.Serial(self.portName, self.bauderate,timeout=0.1)

    def openPort(self):
        self.ser.open()

    def closePort(self):
        self.ser.close()
    
    def readCalibration(self) -> None: #-> AnchorCalRaw:
        rawMessage =self.ser.read_all()
        pass 

    def readWearableLocation(self) -> TrackerReport:
        # TODO: add a condition to make it wait for the whole message to be loaded into the buffer
        # TODO: remap bytes to account for common header
        rawMessage = self.ser.read_all()

        wearableID = rawMessage[0]

        ma = AnchorMessage(int.from_bytes(rawMessage[1:3], byteorder='little'),
                            int.from_bytes(rawMessage[3:7], byteorder='little'),
                            int.from_bytes(rawMessage[7:11], byteorder='little'),
                            int.from_bytes(rawMessage[11:13], byteorder='little'))

        a1 = AnchorMessage(int.from_bytes(rawMessage[13:15], byteorder='little'),
                            int.from_bytes(rawMessage[15:19], byteorder='little'),
                            int.from_bytes(rawMessage[19:23], byteorder='little'),
                            int.from_bytes(rawMessage[23:25], byteorder='little'))

        a2 = AnchorMessage(int.from_bytes(rawMessage[25:27], byteorder='little'),
                            int.from_bytes(rawMessage[27:31], byteorder='little'),
                            int.from_bytes(rawMessage[31:35], byteorder='little'),
                            int.from_bytes(rawMessage[35:37], byteorder='little'))

        a3 = AnchorMessage(int.from_bytes(rawMessage[37:39], byteorder='little'),
                            int.from_bytes(rawMessage[39:43], byteorder='little'),
                            int.from_bytes(rawMessage[43:47], byteorder='little'),
                            int.from_bytes(rawMessage[47:49], byteorder='little'))

        accelX = int.from_bytes(rawMessage[49:51], byteorder='little', signed=True)
        accelZ = int.from_bytes(rawMessage[51:53], byteorder='little', signed=True)
        gyroY = int.from_bytes(rawMessage[53:55], byteorder='little', signed=True)

        mag = (int.from_bytes(rawMessage[55:57], byteorder='little', signed=True),
                int.from_bytes(rawMessage[57:59], byteorder='little', signed=True),
                int.from_bytes(rawMessage[59:61], byteorder='little', signed=True))

        battery = rawMessage[61]

        retval = TrackerReport(wearableID, (ma, a1, a2, a3), accelX, accelZ, gyroY, mag, battery)
        return retval
