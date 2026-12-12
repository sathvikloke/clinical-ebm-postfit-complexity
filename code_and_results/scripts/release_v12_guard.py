import os
import sys

FORBIDDEN_IMPORT_PREFIXES = (
    "ecg_", "scipy", "sklearn", "torch", "interpret", "pandas", "pyarrow", "joblib", "wfdb", "requests", "urllib3",
)


class Guard:
    def __init__(self, root, allowed_read, allowed_write_dirs):
        self.root = os.path.realpath(root)
        self.allowed_read = {os.path.realpath(p) for p in allowed_read}
        self.allowed_write_dirs = [os.path.realpath(p) for p in allowed_write_dirs]
        self.runtime_dirs = sorted({os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix), os.path.realpath(sys.exec_prefix)})
        self.reads_inside = set()
        self.writes = set()
        self.outside = {}
        self.violations = []
        self.imports = set()
        self.active = False

    def _inside(self, path):
        return path == self.root or path.startswith(self.root + os.sep)

    def _writable(self, path):
        return any(path == d or path.startswith(d + os.sep) for d in self.allowed_write_dirs)

    def hook(self, event, args):
        if not self.active:
            return
        if event == "open":
            target, mode = args[0], args[1]
            if isinstance(target, int) or target is None:
                return
            path = os.path.realpath(os.fsdecode(target))
            writing = isinstance(mode, str) and any(c in mode for c in "wax+")
            if isinstance(mode, int):
                writing = bool(mode & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
            if any(path.startswith(d + os.sep) for d in self.runtime_dirs):
                if writing:
                    self.violations.append(("write_into_runtime", path))
                else:
                    self.runtime_reads = getattr(self, "runtime_reads", 0) + 1
                return
            if self._inside(path):
                if writing:
                    if self._writable(path):
                        self.writes.add(path)
                    else:
                        self.violations.append(("write_outside_output", path))
                elif self._writable(path) or path in self.allowed_read or os.path.isdir(path):
                    self.reads_inside.add(path)
                else:
                    self.violations.append(("undeclared_read", path))
            else:
                key = path.split(os.sep)
                bucket = os.sep.join(key[:6])
                self.outside[bucket] = self.outside.get(bucket, 0) + 1
                if writing and not any(path.startswith(p) for p in (os.path.realpath(os.environ.get("MPLCONFIGDIR", "/nonexistent")), os.path.realpath("/dev"))):
                    self.violations.append(("write_outside_root", path))
        elif event == "import":
            name = args[0]
            self.imports.add(name)
            if name.startswith(FORBIDDEN_IMPORT_PREFIXES):
                self.violations.append(("forbidden_import", name))
                raise ImportError(f"V12 guard: forbidden import {name}")
        elif event == "pickle.find_class":
            self.violations.append(("pickle_load", str(args)))
            raise RuntimeError("V12 guard: pickle loading is forbidden")
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn"):
            self.violations.append(("subprocess", str(args[0])[:200]))
            raise RuntimeError("V12 guard: subprocesses are forbidden")
        elif event in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
            self.violations.append(("network", str(args)[:200]))
            raise RuntimeError("V12 guard: network access is forbidden")

    def install(self):
        sys.addaudithook(self.hook)
        self.active = True

    def report(self):
        rel = lambda p: os.path.relpath(p, self.root)
        return {
            "reads_inside_root": sorted(rel(p) for p in self.reads_inside if os.path.isfile(p)),
            "writes": sorted(rel(p) if self._inside(p) else p for p in self.writes),
            "outside_root_open_counts_by_prefix": dict(sorted(self.outside.items())),
            "violations": self.violations,
            "forbidden_import_prefixes": list(FORBIDDEN_IMPORT_PREFIXES),
            "runtime_prefix_reads": getattr(self, "runtime_reads", 0),
            "runtime_dirs": self.runtime_dirs,
            "imported_top_level_modules": sorted({m.split(".")[0] for m in self.imports}),
        }
