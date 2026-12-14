"""Linux subprocess boundary for a single local Poppler command. PDF arrives on stdin."""
import ctypes as c
import os
from pathlib import Path
import resource
import sys


def isolate(tool):
    # Minimal runtime tree. No user folders, credentials, network, file writes or
    # subprocess tools besides the one Poppler executable. Require Landlock ABI 4.
    libc = c.CDLL(None, use_errno=True)
    seccomp = c.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.restype = c.c_void_p
    seccomp.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    seccomp.seccomp_load.argtypes = [c.c_void_p]
    sandbox = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not sandbox:
        raise RuntimeError('Missing syscall filter')
    for syscall in (b'socket', b'socketpair', b'connect', b'clone', b'clone3', b'ptrace',
                    b'process_vm_writev', b'process_vm_readv', b'io_uring_setup'):
        code = seccomp.seccomp_syscall_resolve_name(syscall)
        if code >= 0 and seccomp.seccomp_rule_add(sandbox, 0x50001, code, 0):  # EPERM
            raise RuntimeError('Unable to isolate PDF reader')
    abi = libc.syscall(444, 0, 0, 1)  # landlock_create_ruleset, VERSION
    if abi < 4 or sys.platform != 'linux' or os.uname().machine not in ('x86_64', 'aarch64'):
        raise RuntimeError('PDF ingestion requires Linux Landlock ABI 4+')
    rules = (c.c_uint64 * 2)((1 << 15) - 1, 3)  # FS through TRUNCATE, TCP bind/connect
    fd = libc.syscall(444, c.byref(rules), c.sizeof(rules), 0)
    if fd < 0:
        raise OSError(c.get_errno())

    class PathRule(c.Structure):
        _layout_ = 'ms'
        _pack_ = 1
        _fields_ = [('rights', c.c_uint64), ('parent', c.c_int32)]

    for name, rights in ((tool, 5), ('/usr/lib', 13), ('/usr/lib64', 13), ('/lib', 13),
                         ('/lib64', 13), ('/usr/share/fonts', 12), ('/etc/fonts', 12),
                         ('/var/cache/fontconfig', 12), ('/usr/share/poppler', 12),
                         ('/etc/ld.so.cache', 4), ('/usr/share/fontconfig', 12)):
        if Path(name).exists():
            target = os.open(name, os.O_PATH | os.O_CLOEXEC)
            rule = PathRule(rights, target)
            if libc.syscall(445, fd, 1, c.byref(rule), 0) != 0:
                raise OSError(c.get_errno())
            os.close(target)
    if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(446, fd, 0) or seccomp.seccomp_load(sandbox):
        raise OSError(c.get_errno())
    os.close(fd)
    for kind, limit in ((resource.RLIMIT_AS, 768 << 20), (resource.RLIMIT_CPU, 10),
                        (resource.RLIMIT_FSIZE, 8 << 20), (resource.RLIMIT_NOFILE, 64),
                        (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(kind, (limit, limit))


if __name__ == '__main__':
    command = sys.argv[1:]
    if command[0] not in ('/usr/bin/pdfinfo', '/usr/bin/pdftotext', '/usr/bin/pdftoppm'):
        raise ValueError('Unknown extraction tool')
    isolate(command[0])
    os.execv(command[0], command)
