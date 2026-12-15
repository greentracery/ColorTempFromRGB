##
## ColorTempFromRGB CV2 Frame Capture module.
## - Capture frame from selected video source & save snapshots
##
## https://github.com/greentracery/ColorTempFromRGB
##

import time
from typing import Optional, Tuple, Union
import cv2
import numpy as np


class VideoCapture:
    """Open & release selected video source, grab and retrieve frames.

    method: get_frame: Read (grab & retrieve) frame from video source
    method: grab: Grab frame from video source
    method: retrieve: Retrieve frame from video source
    method: release: Release video source
    """

    def __init__(self, video_source: Union[int, str] = 0):
        """
        :param video_source: default source (0), url of rtsp stream or filename
        """
        self.video_source = video_source
        self.vid = cv2.VideoCapture(video_source)
        time.sleep(1)

        if not self.vid.isOpened():
            raise ValueError("Unable to open video source: {}".format(video_source))

        # Get video source width and height
        self.width = int(self.vid.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.font = cv2.FONT_HERSHEY_COMPLEX
        self.fontsize = 0.6
        self.default_fontcolor = (0, 250, 0)

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read (grab & retrieve) frame from video source.

        :return: tuple (bool status, RGB frame or None)
        """
        if not self.grab():
            return False, None
        return self.retrieve()

    def grab(self) -> bool:
        """Grab frame from video source.

        :return: bool status
        """
        if hasattr(self, 'vid') and self.vid.isOpened():
            return bool(self.vid.grab())
        return False

    def retrieve(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Retrieve grabbed frame and convert from BGR to RGB.

        :return: tuple (bool status, RGB frame or None)
        """
        if hasattr(self, 'vid') and self.vid.isOpened():
            status, frame = self.vid.retrieve()
            if status and frame is not None:
                return True, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return False, None

    def release(self) -> None:
        """Release video source safely."""
        if hasattr(self, 'vid') and self.vid is not None and self.vid.isOpened():
            self.vid.release()

    def __del__(self) -> None:
        self.release()
