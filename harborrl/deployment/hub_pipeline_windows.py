"""Keep a Windows slot and all its runners in a kill-on-close job."""
import ctypes as ct
from ctypes import wintypes as win


class _BasicLimits(ct.Structure):
    _fields_ = [('process_time', ct.c_int64), ('job_time', ct.c_int64), ('flags', win.DWORD),
                ('min_working_set', ct.c_size_t), ('max_working_set', ct.c_size_t),
                ('active_processes', win.DWORD), ('affinity', ct.c_size_t),
                ('priority', win.DWORD), ('scheduling', win.DWORD)]


class _ExtendedLimits(ct.Structure):
    _fields_ = [('basic', _BasicLimits), ('io_counters', ct.c_uint64 * 6),
                ('memory_limits_and_peaks', ct.c_size_t * 4)]


class ProcessJob:
    def __init__(self, process_handle):
        kernel = ct.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.restype = win.HANDLE
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            raise ct.WinError(ct.get_last_error())
        self.kernel = kernel
        self.handle = win.HANDLE(handle)
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self.handle, 9, ct.byref(limits), ct.sizeof(limits)) or \
                not kernel.AssignProcessToJobObject(self.handle, win.HANDLE(process_handle)):
            error = ct.WinError(ct.get_last_error())
            self.close()
            raise error

    def close(self):
        self.kernel.CloseHandle(self.handle)
