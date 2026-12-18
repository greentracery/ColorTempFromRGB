##
## ImageColorTemp main module
##  - Open video source, get snapshots, calculate average color temperature & IQA
##
## https://github.com/greentracery/ImageColorTemp
##

import sys

if sys.version_info < (3, 6):
    print(
        "Python version 3.6 or higher required! (Current version {}.{})".format(
            sys.version_info.major, sys.version_info.minor
        )
    )
    sys.exit(1)

import argparse
import datetime
import os
import tkinter
from tkinter import messagebox, filedialog
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageTk

from .bbrmodel import ColorTempModel
from .capture import VideoCapture
from .img2layers import IMG2Layers
from .logger import LogWriter
from .frame_quality import get_laplacian_blur_score, get_tenengrad_blur_score, get_pixelation_score, get_fft_pixelation_score 
from .frame_quality import get_illumination_and_contrast, get_noise_level, evaluate_frame_quality


class App:
    """Main GUI App based on TkInter.

    method: popup_handler: Show popup menu
    method: popup_close_handler: Close popup menu
    method: init_capture: Open video source & set init params
    method: exit_handler: Exit & close app
    method: update: Update frame on GUI form
    method: get_frame_info: Return extended info about frame (color temperature, brightness, etc.)
    method: add_frame_info: Draw extended info on frame
    method: snapshot_handler: Make a snapshot of current frame
    """

    def __init__(
        self,
        window: tkinter.Tk,
        window_title: str,
        video_source: Union[int, str] = 0,
        pause: int = 3,
        quality: int = 90,
        mode: str = 'mean',
        logfile: Optional[str] = None,
    ):
        """
        :param window: Tk root window
        :param window_title: title of main window
        :param video_source: camera index (0), rtsp url or video filename
        :param pause: pause between frame updates, sec.
        :param quality: jpeg quality for snapshots (1..100)
        :param mode: 'mean' or 'median' mode for average color & brightness
        :param logfile: path to log file or None
        """
        self.window = window
        self.window.title(window_title)
        self.window.protocol("WM_DELETE_WINDOW", self.exit_handler)

        self.w = self.window.winfo_screenwidth() - 30
        self.h = self.window.winfo_screenheight() - 30

        self.video_source: Union[int, str] = video_source
        self.vid: Optional[VideoCapture] = None
        self.zoom: float = 1.0
        self.photo: Optional[ImageTk.PhotoImage] = None
        self._after_id: Optional[str] = None

        self.pause = pause
        self.quality = quality
        self.mode = mode
        # Trigger immediate first frame update on startup
        self.t0 = 0
        self.is_paused: bool = False

        # Default frame metrics before first frame is processed
        self.RGB: List[int] = [0, 0, 0]
        self.rgbN: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.color_temp: int = 0
        self.distance: float = 0.0
        self.brightness: int = 0
        self.imgmode: str = '(RGB mode)'
        self.frame_quality: Dict[str, Any] = {}

        self.ct = ColorTempModel()
        self.img2rgb = IMG2Layers()
        self.lw = LogWriter(logfile) if logfile is not None else None

        self._log_info("OpenCV version: {}".format(cv2.__version__))

        self.init_capture()

        # Create a canvas that fits the video source size and reuse a single image item
        canvas_w = int(self.vid.width / self.zoom)
        canvas_h = int(self.vid.height / self.zoom)
        self.canvas = tkinter.Canvas(window, width=canvas_w, height=canvas_h)
        self.canvas.pack()
        self.canvas_image_id = self.canvas.create_image(0, 0, anchor=tkinter.NW)

        # Popup menu available by mouse right button click
        self.canvas.bind("<Button-3>", self.popup_handler)
        self.popup_menu = tkinter.Menu(tearoff=0)
        self.popup_menu.add_command(label="Settings", command=self.settings_handler)
        self.popup_menu.add_command(label="Snapshot", command=self.snapshot_handler)
        self.popup_menu.add_command(label="Pause", command=self.pause_handler)
        self.popup_menu.add_command(
            label="Resume", command=self.resume_handler, state=tkinter.DISABLED
        )
        self.popup_menu.add_command(label="Close", command=self.popup_close_handler)
        self.popup_menu.add_separator()
        self.popup_menu.add_command(label="Exit", command=self.exit_handler)
        
        '''
        ## Main menu with buttons
        # Snapshot button
        self.btn_snapshot = tkinter.Button(
            window, text="Snapshot", width=40, command=self.snapshot_handler
        )
        self.btn_snapshot.pack(anchor=tkinter.E, expand=True)
        
        # Pause button
        self.btn_pause = tkinter.Button(
            window, text="Pause", width=40, command=self.pause_handler
        )
        self.btn_pause.pack(anchor=tkinter.E, expand=True)
        
        # Resume button
        self.btn_resume = tkinter.Button(
            window, text="Resume", width=40, command=self.resume_handler, state=tkinter.DISABLED
        )
        self.btn_resume.pack(anchor=tkinter.E, expand=True)

        # Exit button
        self.btn_exit = tkinter.Button(
            window, text="Exit", width=40, command=self.exit_handler
        )
        self.btn_exit.pack(anchor=tkinter.E, expand=True)
        '''
        
        # New horizontal button bar with icons
        self.btn_frame = tkinter.Frame(window)
        self.btn_frame.pack(fill=tkinter.X, padx=8, pady=6)
        
        btn_opts = {"width": 12, "pady": 4}
        
        # Settings button
        self.btn_settings = tkinter.Button(
            self.btn_frame, text="◎ Settings", command=self.settings_handler, **btn_opts
        )
        self.btn_settings.pack(side=tkinter.LEFT, padx=4, expand=True, fill=tkinter.X)
        
        # Snapshot button
        self.btn_snapshot = tkinter.Button(
            self.btn_frame, text="◰ Snapshot", command=self.snapshot_handler, **btn_opts
        )
        self.btn_snapshot.pack(side=tkinter.LEFT, padx=4, expand=True, fill=tkinter.X)
        
        # Pause button
        self.btn_pause = tkinter.Button(
            self.btn_frame, text="■ Pause", command=self.pause_handler, **btn_opts
        )
        self.btn_pause.pack(side=tkinter.LEFT, padx=4, expand=True, fill=tkinter.X)
        
        # Resume button
        self.btn_resume = tkinter.Button(
            self.btn_frame,
            text="▶ Resume",
            command=self.resume_handler,
            state=tkinter.DISABLED,
            **btn_opts,
        )
        self.btn_resume.pack(side=tkinter.LEFT, padx=4, expand=True, fill=tkinter.X)
        
        # Exit button
        self.btn_exit = tkinter.Button(
            self.btn_frame, text="✖ Exit", command=self.exit_handler, **btn_opts
        )
        self.btn_exit.pack(side=tkinter.LEFT, padx=4, expand=True, fill=tkinter.X)
        
        self.delay = 50
        self.update()
        self.window.mainloop()

    def _log_info(self, msg: str) -> None:
        print(msg)
        if self.lw:
            self.lw.log_info(msg)

    def _log_warning(self, msg: str) -> None:
        print(msg)
        if self.lw:
            self.lw.log_warning(msg)

    def _log_error(self, msg: str) -> None:
        print(msg)
        if self.lw:
            self.lw.log_error(msg)

    def popup_handler(self, event: tkinter.Event) -> None:
        """Show popup menu."""
        self.popup_menu.post(event.x_root, event.y_root)

    def popup_close_handler(self) -> None:
        """Close popup menu."""
        self.popup_menu.unpost()

    def pause_handler(self) -> None:
        """Pause video frame capturing and processing."""
        if not self.is_paused:
            self.is_paused = True
            self.btn_pause.config(state=tkinter.DISABLED)
            self.btn_resume.config(state=tkinter.NORMAL)
            self.popup_menu.entryconfig("Pause", state=tkinter.DISABLED)
            self.popup_menu.entryconfig("Resume", state=tkinter.NORMAL)
            self._log_info("Capture paused")
    
    def resume_handler(self) -> None:
        """Resume video frame capturing and processing."""
        if self.is_paused:
            self.is_paused = False
            self.t0 = 0  # Принудительно обновить кадр сразу после возобновления
            self.btn_pause.config(state=tkinter.NORMAL)
            self.btn_resume.config(state=tkinter.DISABLED)
            self.popup_menu.entryconfig("Pause", state=tkinter.NORMAL)
            self.popup_menu.entryconfig("Resume", state=tkinter.DISABLED)
            self._log_info("Capture resumed")
    
    def settings_handler(self) -> None:
        """Open modal window to change video source."""
        self.settings_window = tkinter.Toplevel(self.window)
        self.settings_window.title("Settings")
        
        #self.settings_window.geometry("320x260")
        #self.settings_window.resizable(False, False)
        
        self.settings_window.geometry("480x260")
        self.settings_window.minsize(480, 260)
        self.settings_window.maxsize(640, 380)
        
        self.settings_window.protocol(
            "WM_DELETE_WINDOW", lambda: self.dismiss_settings(self.settings_window)
        )
        
        form_frame = tkinter.Frame(self.settings_window, padx=12, pady=10)
        form_frame.pack(fill=tkinter.BOTH, expand=True)
        form_frame.columnconfigure(1, weight=1)
        
        # Video source
        tkinter.Label(form_frame, text="Video source (0 = default):", anchor=tkinter.W).grid(
            row=0, column=0, sticky=tkinter.W, pady=6
        )
        #self.settings_window.vsource = tkinter.Entry(form_frame)
        #
        #self.settings_window.vsource = tkinter.Entry(self.settings_window)
        #self.settings_window.vsource.insert(0, str(self.video_source))
        #self.settings_window.vsource.pack(anchor=tkinter.N, fill=tkinter.X, padx=12, pady=4)
        
        source_frame = tkinter.Frame(form_frame)
        source_frame.grid(row=0, column=1, sticky=tkinter.EW, padx=(8, 0), pady=6)
        source_frame.columnconfigure(0, weight=1)
        
        self.settings_window.vsource = tkinter.Entry(source_frame)
        
        current_source = (
            str(self.video_source) if self.video_source is not None and str(self.video_source) != "" else "0"
        )
        self.settings_window.vsource.insert(0, current_source)
        #self.settings_window.vsource.grid(row=0, column=1, sticky=tkinter.EW, padx=(8, 0), pady=6)
        self.settings_window.vsource.grid(row=0, column=0, sticky=tkinter.EW)
        
        # Clear video source button
        btn_clear = tkinter.Button(
            source_frame, text="✕", width=3, command=self.clear_video_source
        )
        btn_clear.grid(row=0, column=1, padx=(4, 0))
        
        # Button to select video/image from file
        btn_browse = tkinter.Button(
            source_frame, text="...", width=3, command=self.browse_video_file 
        )
        btn_browse.grid(row=0, column=2, padx=(4, 0))
        
        # Button to scan local web-camera(s)
        btn_scan = tkinter.Button(
            source_frame, text="⌖", width=3, command=self.scan_cameras
        )
        btn_scan.grid(row=0, column=3, padx=(4, 0))
        
        # Pause (-p): [1..60], default 3
        tkinter.Label(form_frame, text="Pause, sec (1..60):", anchor=tkinter.W).grid(
            row=1, column=0, sticky=tkinter.W, pady=6
        )
        self.settings_window.pause_var = tkinter.IntVar(value=self.pause)
        self.settings_window.pause_spin = tkinter.Spinbox(
            form_frame, from_=1, to=60, textvariable=self.settings_window.pause_var, width=10
        )
        self.settings_window.pause_spin.grid(row=1, column=1, sticky=tkinter.W, padx=(8, 0), pady=6)
        
        # Mode (-m): ['mean', 'median'], default 'mean'
        tkinter.Label(form_frame, text="Average mode:", anchor=tkinter.W).grid(
            row=2, column=0, sticky=tkinter.W, pady=6
        )
        self.settings_window.mode_var = tkinter.StringVar(value=self.mode)
        self.settings_window.mode_menu = tkinter.OptionMenu(
            form_frame, self.settings_window.mode_var, "mean", "median"
        )
        self.settings_window.mode_menu.config(width=10)
        self.settings_window.mode_menu.grid(row=2, column=1, sticky=tkinter.W, padx=(8, 0), pady=6)
        
        # Quality (-q): [10..100], default 90
        tkinter.Label(form_frame, text="JPEG quality (10..100):", anchor=tkinter.W).grid(
            row=3, column=0, sticky=tkinter.W, pady=6
        )
        self.settings_window.quality_var = tkinter.IntVar(value=self.quality)
        self.settings_window.quality_spin = tkinter.Spinbox(
            form_frame, from_=10, to=100, textvariable=self.settings_window.quality_var, width=10
        )
        self.settings_window.quality_spin.grid(row=3, column=1, sticky=tkinter.W, padx=(8, 0), pady=6)
        
        btn = tkinter.Button(
            self.settings_window,
            text="Save Settings",
            width=25,
            command=self.save_settings_handler,
        )
        btn.pack(anchor=tkinter.CENTER, padx=8, pady=(4, 12))

        self.settings_window.grab_set()
        self.settings_window.focus_set()
        self.settings_window.wait_window()
    
    def clear_video_source(self) -> None:
        """Clear video_source field."""
        self.settings_window.vsource.delete(0, tkinter.END)
        self.settings_window.vsource.focus_set()
    
    def scan_cameras(self, max_index: int = 5) -> None:
        """Scan available camera indices and insert the first found into video_source."""
        available: List[int] = []
        current_idx = self.video_source if isinstance(self.video_source, int) else None
        
        for idx in range(max_index + 1):
            if idx == current_idx and self.vid is not None:
                available.append(idx)
                continue
            cap = cv2.VideoCapture(idx)
            try:
                if cap is not None and cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available.append(idx)
            finally:
                if cap is not None:
                    cap.release()
        
        if available:
            self.settings_window.vsource.delete(0, tkinter.END)
            self.settings_window.vsource.insert(0, str(available[0]))
            indices_str = ", ".join(str(i) for i in available)
            self._log_info("Available camera indices found: {}".format(indices_str))
            messagebox.showinfo(
                "Camera Scan",
                "Available camera indices: {}\n\nSelected: {}".format(
                    indices_str, available[0]
                ),
                parent=self.settings_window,
            )
        else:
            self._log_warning("No available cameras found (checked 0..{})".format(max_index))
            messagebox.showwarning(
                "Camera Scan",
                "No available cameras found (checked indices 0..{}).".format(max_index),
                parent=self.settings_window,
            )
    
    def browse_video_file(self) -> None:
        """ Open file dialog to select a video or image file for video_source."""
        filepath = filedialog.askopenfilename(
            parent=self.settings_window,
            title="Select video or image file",
            filetypes=[
                (
                    "Video & Image files",
                    "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm *.mjpeg *.jpg *.jpeg *.png *.bmp",
                ),
                ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm *.mjpeg"),
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if filepath:
            self.settings_window.vsource.delete(0, tkinter.END)
            self.settings_window.vsource.insert(0, filepath)

    def dismiss_settings(self, window: tkinter.Toplevel) -> None:
        window.grab_release()
        window.destroy()

    def save_settings_handler(self) -> None:
        raw_source = self.settings_window.vsource.get().strip()
        raw_pause = self.settings_window.pause_spin.get().strip()
        raw_mode = self.settings_window.mode_var.get().strip().lower()
        raw_quality = self.settings_window.quality_spin.get().strip()
        self.dismiss_settings(self.settings_window)
        
        # Validate and apply pause [1..60], default 3
        try:
            new_pause = int(raw_pause)
            if not (1 <= new_pause <= 60):
                raise ValueError
        except ValueError:
            self._log_warning("Invalid pause '{}', keeping {} sec.".format(raw_pause, self.pause))
            new_pause = self.pause
        
        # Validate and apply mode ['mean', 'median'], default 'mean'
        new_mode = raw_mode if raw_mode in ("mean", "median") else self.mode
        
        # Validate and apply quality [10..100], default 90
        try:
            new_quality = int(raw_quality)
            if not (10 <= new_quality <= 100):
                raise ValueError
        except ValueError:
            self._log_warning(
                "Invalid quality '{}', keeping {}.".format(raw_quality, self.quality)
            )
            new_quality = self.quality
        
        params_changed = (
            new_pause != self.pause or new_mode != self.mode or new_quality != self.quality
        )
        if params_changed:
            self.pause = new_pause
            self.mode = new_mode
            self.quality = new_quality
            self._log_info(
                "Settings updated: pause={} sec., mode={}, quality={}".format(
                    self.pause, self.mode, self.quality
                )
            )
            # Force immediate frame update with new parameters
            self.t0 = 0
        
        if not raw_source:
            self._log_warning("New video source is empty!")
            return

        new_source: Union[int, str] = int(raw_source) if raw_source.isdigit() else raw_source

        if new_source == self.video_source:
            #self._log_warning("Video source was not changed!")
            if not params_changed:
                self._log_warning("Settings were not changed!")
            return

        self._log_info("Try to open new video source: {}".format(new_source))
        old_source = self.video_source
        
        # Cancel pending update/reconnect timers while switching source
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        
        try:
            self.video_source = new_source
            #self.init_capture(exit_on_fail=False)
            if not self.init_capture(exit_on_fail=False):
                raise RuntimeError("init_capture returned False")
            if hasattr(self, 'canvas') and self.vid is not None:
                self.canvas.config(
                    width=int(self.vid.width / self.zoom),
                    height=int(self.vid.height / self.zoom),
                )
            # Force immediate frame update for new source
            self.t0 = 0
            if self.is_paused:
                self.resume_handler()
            else:
                self._after_id = self.window.after(self.delay, self.update)
            
        except Exception as e:
            self._log_error("Failed to open new source {}: {!r}".format(new_source, e))
            self.video_source = old_source
            # Re-open previous source if it was released or finished
            self.init_capture(exit_on_fail=False)
            self._after_id = self.window.after(self.delay, self.update)
            messagebox.showerror(
                "Video Source Error",
                "Failed to open video source:\n{}\n\nReverted to: {}".format(new_source, old_source),
                parent=self.window,
            )

    def init_capture(self, exit_on_fail: bool = True) -> bool:
        """Open video source & set initial params."""
        try:
            if self.vid is not None:
                self.vid.release()
                self.vid = None
            
            self.vid = VideoCapture(self.video_source)
            
            zoom_x = self.vid.width / self.w if self.vid.width > self.w else 1.0
            zoom_y = self.vid.height / self.h if self.vid.height > self.h else 1.0
            self.zoom = max(zoom_x, zoom_y)

            info_msg = "Source: {}, width: {}, height: {}, every {} sec.".format(
                self.video_source, self.vid.width, self.vid.height, self.pause
            )
            self._log_info(info_msg)
            return True

        except Exception as e:
            self._log_error(repr(e))
            if exit_on_fail:
                self.exit_handler()
            return False

    def exit_handler(self) -> None:
        """Release resources, exit & close app."""
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
        if self.vid is not None:
            self.vid.release()
        self.window.destroy()
        print("Bye!")

    def _reconnect_camera(self) -> None:
        """Non-blocking reconnection attempt scheduled via Tkinter event loop."""
        if not self.init_capture(exit_on_fail=False):
            self._after_id = self.window.after(10000, self._reconnect_camera)
        else:
            self._after_id = self.window.after(self.delay, self.update)

    def update(self) -> None:
        """Update frame on GUI form without blocking the main thread."""
        if self.is_paused:
            self._after_id = self.window.after(self.delay, self.update)
            return
        
        dt = datetime.datetime.now()

        if self.vid is None or not self.vid.grab():
            warn_msg = "{} Can not capture image from camera".format(
                dt.strftime("%d.%m.%Y %H:%M:%S")
            )
            self._log_warning(warn_msg)
            if self.vid is not None:
                self.vid.release()
            # Schedule non-blocking reconnect in 10 seconds instead of time.sleep(10)
            self._after_id = self.window.after(10000, self._reconnect_camera)
            return

        t2 = int(dt.timestamp())
        if t2 >= self.t0 + self.pause:
            status = False
            frame = None
            try:
                status, frame = self.vid.retrieve()
            except Exception as e:
                warn_msg = "{} No frame ({})".format(dt.strftime("%d.%m.%Y %H:%M:%S"), e)
                self._log_warning(warn_msg)

            if status and frame is not None:
                (
                    self.RGB,
                    self.rgbN,
                    self.color_temp,
                    self.distance,
                    self.brightness,
                ) = self.get_frame_info(frame)
                
                self.frame_quality = evaluate_frame_quality(frame)

                annotated_frame = self.add_frame_info(frame, dt)

                ts_str = dt.strftime("%d.%m.%Y %H:%M:%S")
                self._log_info(
                    "{} Average R,G,B = {}, {}, {} ({}, {}, {})".format(
                        ts_str,
                        self.RGB[0],
                        self.RGB[1],
                        self.RGB[2],
                        self.rgbN[0],
                        self.rgbN[1],
                        self.rgbN[2],
                    )
                )
                self._log_info(
                    "{} Average color temperature {} K ({}), brightness {}% {}".format(
                        ts_str,
                        self.color_temp,
                        self.distance,
                        self.brightness,
                        self.imgmode,
                    )
                )
                
                _metrics = self.frame_quality.get('metrics') or {}
                
                self._log_info(
                    "{} IQA:{} ({}), Lap:{}, Tng:{}, noise:{}, pix:{}, illumination:{}, contrast:{}".format(
                        ts_str,
                        self.frame_quality.get('score'),
                        self.frame_quality.get('status'),
                        _metrics.get('laplacian'),
                        _metrics.get('tenengrad'),
                        _metrics.get('noise'),
                        _metrics.get('pixelation'),
                        _metrics.get('illumination'),
                        _metrics.get('contrast'),
                    )
                )
                
                if self.frame_quality.get('issues'):
                    self._log_info(
                        "{} Issues: {}".format(
                            ts_str,
                            ", ".join(self.frame_quality.get('issues')),
                        )
                    )
                    
                self.t0 = t2

                image = Image.fromarray(annotated_frame)
                if self.zoom > 1.0:
                    image = image.resize(
                        (int(self.vid.width / self.zoom), int(self.vid.height / self.zoom))
                    )

                self.photo = ImageTk.PhotoImage(image)
                # Update existing canvas image item instead of creating a new one each tick
                self.canvas.itemconfig(self.canvas_image_id, image=self.photo)

        self._after_id = self.window.after(self.delay, self.update)

    def get_frame_info(
        self, frame: np.ndarray
    ) -> Tuple[List[int], Tuple[float, float, float], int, float, int]:
        """Return extended info about frame, including color temperature and brightness.

        :param frame: RGB frame from video source (numpy array)
        :return: tuple (RGB, rgbN, color_temp, distance, brightness)
        """
        r, g, b = self.img2rgb.get_rgb_matrix(frame)
        rgb = self.img2rgb.get_average_colorvalues([r, g, b], self.mode)
        brightness = self.img2rgb.get_average_brightness(rgb)
        rgbn = self.ct.rgb_normalize(rgb[0], rgb[1], rgb[2])
        color_temp, distance = self.ct.get_color_temp_from_rgbn(rgbn[0], rgbn[1], rgbn[2])

        if np.array_equal(r, g) and np.array_equal(g, b):
            self.imgmode = '(Night/grayscale mode)'
        else:
            self.imgmode = '(RGB mode)'

        return rgb, rgbn, color_temp, distance, brightness

    def add_frame_info(self, frame: np.ndarray, dt: datetime.datetime) -> np.ndarray:
        """Draw extended info on RGB frame.

        :param frame: RGB frame from video source (numpy array)
        :param dt: datetime
        :return: annotated RGB frame (numpy array)
        """
        out_frame = frame.copy()
        rgbn_255 = self.ct.rgb_from_normal(self.rgbN[0], self.rgbN[1], self.rgbN[2])

        font = self.vid.font if self.vid is not None else cv2.FONT_HERSHEY_COMPLEX
        fontsize = self.vid.fontsize if self.vid is not None else 0.6
        fontcolor = self.vid.default_fontcolor if self.vid is not None else (0, 250, 0)
        width = self.vid.width if self.vid is not None else out_frame.shape[1]
        height = self.vid.height if self.vid is not None else out_frame.shape[0]

        cv2.putText(
            out_frame,
            dt.strftime("%d.%m.%Y %H:%M:%S"),
            (10, 25),
            font,
            fontsize,
            fontcolor,
            1,
        )
        cv2.putText(
            out_frame,
            "width:{}, height:{} {}".format(width, height, self.imgmode),
            (10, 50),
            font,
            fontsize,
            fontcolor,
            1,
        )
        cv2.putText(
            out_frame,
            "Average R,G,B = {}, {}, {} ({}, {}, {})".format(
                self.RGB[0],
                self.RGB[1],
                self.RGB[2],
                self.rgbN[0],
                self.rgbN[1],
                self.rgbN[2],
            ),
            (10, 75),
            font,
            fontsize,
            fontcolor,
            1,
        )
        cv2.putText(
            out_frame,
            "Average color temperature {} K ({}), brightness {}%".format(
                self.color_temp, self.distance, self.brightness
            ),
            (10, 100),
            font,
            fontsize,
            fontcolor,
            1,
        )
        # Draw color swatches in RGB (since out_frame is in RGB color space)
        cv2.rectangle(
            out_frame,
            (10, 120),
            (50, 160),
            (self.RGB[0], self.RGB[1], self.RGB[2]),
            -1,
        )
        cv2.rectangle(
            out_frame,
            (50, 120),
            (90, 160),
            (rgbn_255[0], rgbn_255[1], rgbn_255[2]),
            -1,
        )
        cv2.rectangle(
            out_frame,
            (10, 120),
            (90, 160),
            fontcolor,
            1,
        )
        
        # Add IQA & issues:
        _fq = getattr(self, 'frame_quality', None) or {}
        _metrics = _fq.get('metrics') or {}
        cv2.putText(
            out_frame,
            "IQA:{} ({})".format(
                _fq.get('score'),
                _fq.get('status'),
            ),
            (10, 185),
            font,
            fontsize,
            fontcolor,
            1,
        )
        cv2.putText(
            out_frame,
            "Lap:{}, Tng:{}, noise:{}, pix:{}, illumination:{}, contrast:{}".format(
                _metrics.get('laplacian'),
                _metrics.get('tenengrad'),
                _metrics.get('noise'),
                _metrics.get('pixelation'),
                _metrics.get('illumination'),
                _metrics.get('contrast'),
            ),
            (10, 210),
            font,
            fontsize,
            fontcolor,
            1,
        )
        
        if _fq.get('issues'):
            cv2.putText(
                out_frame,
                "Issues: {}".format(
                    ", ".join(_fq.get('issues')),
                ),
                (10, 235),
                font,
                fontsize,
                (250, 0, 0),
                1,
            )
        
        return out_frame

    def snapshot_handler(self) -> None:
        """Capture current frame, calculate fresh metrics, and save JPEG snapshot with configured quality."""
        if self.vid is None:
            return

        imgdir = 'snapshots'
        target_path = os.path.join(os.getcwd(), imgdir)
        if not os.path.exists(target_path):
            os.makedirs(target_path)

        status, frame = self.vid.get_frame()

        if status and frame is not None:
            dt = datetime.datetime.now()

            # Calculate up-to-date metrics for the captured snapshot frame
            (
                self.RGB,
                self.rgbN,
                self.color_temp,
                self.distance,
                self.brightness,
            ) = self.get_frame_info(frame)
            self.frame_quality = evaluate_frame_quality(frame)

            annotated_frame = self.add_frame_info(frame, dt)
            bgr_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
            result, imgencode = cv2.imencode(".jpg", bgr_frame, encode_param)

            if result:
                filename = os.path.join(
                    target_path, "frame-{}.jpg".format(dt.strftime("%d-%m-%Y-%H-%M-%S"))
                )
                with open(filename, "wb") as f:
                    f.write(imgencode.tobytes())

                self._log_info("{} saved!".format(filename))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate average color temperature for frame"
    )
    parser.add_argument(
        "-url", "--urlsource", type=str, help="Open IP video stream for video capturing"
    )
    parser.add_argument(
        "-file", "--filesource", type=str, help="Open video file or image file sequence"
    )
    parser.add_argument("-ci", "--camindex", type=int, help="Camera index")
    parser.add_argument(
        "-p", "--pause", type=int, default=3, help="Pause between log messages (sec., default 3)"
    )
    parser.add_argument(
        "-m", "--mode", type=str, default="mean", help="Mean or median mode for average values"
    )
    parser.add_argument(
        "-q", "--quality", type=int, default=90, help="JPEG quality (1..100, default 90)"
    )
    parser.add_argument("-log", "--logfile", type=str, help="Log to file")
    return parser.parse_args()


def cli_main() -> None:
    """ Запуск приложения """
    args = parse_args()

    video_source: Union[int, str] = 0
    if args.urlsource:
        video_source = str(args.urlsource)
    elif args.filesource:
        video_source = str(args.filesource)
    elif args.camindex is not None:
        video_source = int(args.camindex)

    mode = args.mode.lower() if args.mode and args.mode.lower() in ('mean', 'median') else 'mean'
    pause = int(args.pause) if args.pause and args.pause > 0 else 3
    quality = int(args.quality) if args.quality and 0 < args.quality <= 100 else 90
    logfile = args.logfile if args.logfile else None

    try:
        App(
            tkinter.Tk(),
            "Color Temperature From RGB",
            video_source,
            pause,
            quality,
            mode,
            logfile,
        )
    except Exception as e:
        print(repr(e))
        sys.exit(2)

if __name__ == "__main__":
    cli_main()
