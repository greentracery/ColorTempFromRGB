##
## ColorTempFromRGB LogWriter module
## - Write logfile
##
## https://github.com/greentracery/ColorTempFromRGB
##

import logging
import os
import traceback as tr
from typing import Any, Optional, Union


class LogWriter:
    """Create & write logfile.

    method: log_error: Write error message (with optional trace) into logfile
    method: log_warning: Write warning message into logfile
    method: log_info: Write info message into logfile
    method: exception_trace: Extract last stack frame summary of exception/error
    method: close: Close and detach file handlers safely
    """

    def __init__(self, logname: str, mode: str = 'w'):
        """
        :param logname: name of log file (or relative/absolute path)
        :param mode: file open mode (default 'w' - overwrite on startup)
        """
        if os.path.isabs(logname) or os.path.dirname(logname):
            logfile = os.path.abspath(logname)
            logdir = os.path.dirname(logfile)
        else:
            logdir = os.path.join(os.getcwd(), 'logs')
            logfile = os.path.join(logdir, logname)

        if logdir and not os.path.exists(logdir):
            os.makedirs(logdir)

        logger = logging.getLogger("ColorTempFromRGB.{}".format(logfile))
        logger.setLevel(logging.INFO)
        logger.propagate = False

        # Avoid duplicate log entries if LogWriter is instantiated multiple times for the same file
        if not logger.handlers:
            log_handler = logging.FileHandler(logfile, mode=mode, encoding='utf-8')
            log_formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            log_handler.setFormatter(log_formatter)
            logger.addHandler(log_handler)

        self.logger = logger
        self.logfile = logfile

    def log_error(self, e: Union[BaseException, Any], trace_error: bool = False) -> None:
        """Write error message (with optional trace) into logfile.

        :param e: Exception/Error instance or error message string
        :param trace_error: Include traceback details for exception if True
        """
        self.logger.error(e)
        if trace_error:
            e_trace = self.exception_trace(e)
            if e_trace is not None:
                msg = "See also: file {}, line {}, string `{}`".format(
                    e_trace.filename, e_trace.lineno, e_trace.line
                )
                self.logger.error(msg)
            elif isinstance(e, BaseException):
                # Fallback if exception has no active __traceback__ attached
                formatted_tb = "".join(tr.format_exception_only(type(e), e)).strip()
                if formatted_tb:
                    self.logger.error("Exception details: {}".format(formatted_tb))

    def log_warning(self, msg: Any) -> None:
        """Write warning message into logfile.

        :param msg: Message text
        """
        self.logger.warning(msg)

    def log_info(self, msg: Any) -> None:
        """Write info message into logfile.

        :param msg: Message text
        """
        self.logger.info(msg)

    @staticmethod
    def exception_trace(e: Any) -> Optional[tr.FrameSummary]:
        """Safely extract the last FrameSummary from an exception traceback.

        :param e: Exception or error object
        :return: FrameSummary or None if traceback is unavailable
        """
        if not isinstance(e, BaseException) or e.__traceback__ is None:
            return None

        tb_exc = tr.TracebackException(
            exc_type=type(e), exc_value=e, exc_traceback=e.__traceback__
        )
        if not tb_exc.stack:
            return None

        return tb_exc.stack[-1]

    def close(self) -> None:
        """Flush and close all file handlers attached to this logger."""
        if hasattr(self, 'logger') and self.logger is not None:
            for handler in list(self.logger.handlers):
                try:
                    handler.flush()
                    handler.close()
                finally:
                    self.logger.removeHandler(handler)

    def __del__(self) -> None:
        self.close()
