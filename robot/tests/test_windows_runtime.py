"""Process-local Windows runtime and lazy dependency checks; no native ML loads."""
import builtins
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import ct2_core as core
import windows_runtime as runtime


class WindowsRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.system_dir = Path(self.temporary.name).resolve()
        self.addCleanup(self.temporary.cleanup)
        self.handles = patch.dict(runtime._RUNTIME_HANDLES, clear=True)
        self.handles.start()
        self.addCleanup(self.handles.stop)

    def make_dlls(self, names=None):
        for name in names or runtime._RUNTIME_NAMES:
            (self.system_dir / name).write_bytes(b"mock runtime; never loaded")

    def test_non_windows_does_not_inspect_or_load_dlls(self):
        with patch.object(runtime.sys, "platform", "linux"), \
             patch.object(runtime, "system_directory") as directory, \
             patch.object(runtime.ctypes, "WinDLL", create=True) as load:
            runtime.preload_windows_runtime()
        directory.assert_not_called()
        load.assert_not_called()
        self.assertEqual(runtime._RUNTIME_HANDLES, {})

    def test_system_directory_comes_from_windows_api_not_environment(self):
        def get_directory(buffer, capacity):
            self.assertGreater(capacity, len(str(self.system_dir)))
            buffer.value = str(self.system_dir)
            return len(buffer.value)

        kernel = SimpleNamespace(GetSystemDirectoryW=Mock(side_effect=get_directory))
        with patch.object(runtime.sys, "platform", "win32"), \
             patch.dict(os.environ, {"SystemRoot": "untrusted-root", "WINDIR": "untrusted-windir"}), \
             patch.object(runtime.ctypes, "WinDLL", create=True, return_value=kernel) as load:
            directory = runtime.system_directory()
        self.assertEqual(directory, self.system_dir)
        load.assert_called_once_with("kernel32.dll", winmode=0x800, use_last_error=True)
        self.assertIsNotNone(kernel.GetSystemDirectoryW.argtypes)
        self.assertIsNotNone(kernel.GetSystemDirectoryW.restype)

    def test_windows_api_cannot_supply_a_relative_runtime_directory(self):
        def get_directory(buffer, capacity):
            buffer.value = "relative/System32"
            return len(buffer.value)

        kernel = SimpleNamespace(GetSystemDirectoryW=Mock(side_effect=get_directory))
        with patch.object(runtime.sys, "platform", "win32"), \
             patch.object(runtime.ctypes, "WinDLL", create=True, return_value=kernel):
            with self.assertRaisesRegex(RuntimeError, "absolute"):
                runtime.system_directory()

    def test_only_absolute_system_dlls_are_loaded_and_handles_are_retained(self):
        self.make_dlls()
        retained = [object() for _ in runtime._RUNTIME_NAMES]
        with patch.object(runtime.sys, "platform", "win32"), \
             patch.object(runtime, "system_directory", return_value=self.system_dir), \
             patch.object(runtime.ctypes, "WinDLL", create=True, side_effect=retained) as load:
            runtime.preload_windows_runtime()
            runtime.preload_windows_runtime()
        self.assertEqual(load.call_args_list, [
            call(str(self.system_dir / name), winmode=0x800, use_last_error=True)
            for name in runtime._RUNTIME_NAMES
        ])
        for name, handle in zip(runtime._RUNTIME_NAMES, retained):
            self.assertIs(runtime._RUNTIME_HANDLES[name], handle)

    def test_missing_runtime_explains_repair_and_can_be_retried(self):
        self.make_dlls(runtime._RUNTIME_NAMES[:-1])
        with patch.object(runtime.sys, "platform", "win32"), \
             patch.object(runtime, "system_directory", return_value=self.system_dir), \
             patch.object(runtime.ctypes, "WinDLL", create=True) as load:
            with self.assertRaises(RuntimeError) as raised:
                runtime.preload_windows_runtime()
            self.assertIn(runtime._RUNTIME_NAMES[-1], str(raised.exception))
            self.assertIn("Visual C++", str(raised.exception))
            first_handles = dict(runtime._RUNTIME_HANDLES)
            self.make_dlls([runtime._RUNTIME_NAMES[-1]])
            runtime.preload_windows_runtime()
        self.assertEqual(load.call_count, len(runtime._RUNTIME_NAMES))
        self.assertEqual(set(runtime._RUNTIME_HANDLES), set(runtime._RUNTIME_NAMES))
        for name, handle in first_handles.items():
            self.assertIs(runtime._RUNTIME_HANDLES[name], handle)

    def test_runtime_load_failure_is_actionable_without_marking_success(self):
        self.make_dlls()
        error = OSError("[WinError 1114] A dynamic link library initialization routine failed")
        error.winerror = 1114
        with patch.object(runtime.sys, "platform", "win32"), \
             patch.object(runtime, "system_directory", return_value=self.system_dir), \
             patch.object(runtime.ctypes, "WinDLL", create=True, side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                runtime.preload_windows_runtime()
        self.assertIn("1114", str(raised.exception))
        self.assertIn("Visual C++", str(raised.exception))
        self.assertEqual(runtime._RUNTIME_HANDLES, {})
        self.assertIs(raised.exception.__cause__, error)


class InferenceDependencyTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(__version__="test")
        self.transformers = SimpleNamespace(__version__="4.51.3")
        self.real_import = builtins.__import__
        self.real_import_module = core.importlib.import_module

    def importer(self, failure=None, events=None):
        def import_module(name, *args, **kwargs):
            if name in ("torch", "transformers"):
                if events is not None:
                    events.append(name)
                if failure is not None and name == failure[0]:
                    raise failure[1]
                return self.torch if name == "torch" else self.transformers
            return self.real_import_module(name, *args, **kwargs)
        return import_module

    def test_runtime_is_prepared_before_any_torch_import(self):
        events = []
        with patch.object(core, "preload_windows_runtime", side_effect=lambda: events.append("runtime")), \
             patch.object(core.importlib, "import_module", side_effect=self.importer(events=events)):
            dependencies = core.load_inference_dependencies()
        self.assertEqual(events, ["runtime", "torch", "transformers"])
        self.assertEqual(dependencies, (self.torch, self.transformers))

    def test_failed_runtime_preparation_never_imports_torch(self):
        events = []
        with patch.object(core, "preload_windows_runtime", side_effect=RuntimeError("Visual C++ runtime missing")), \
             patch.object(core.importlib, "import_module", side_effect=self.importer(events=events)):
            with self.assertRaisesRegex(RuntimeError, r"Visual C\+\+"):
                core.load_inference_dependencies()
        self.assertEqual(events, [])

    def test_missing_packages_name_the_missing_module_and_install_requirements(self):
        for name in ("torch", "transformers"):
            error = ModuleNotFoundError(f"No module named '{name}'", name=name)
            with self.subTest(name=name), \
                 patch.object(core, "preload_windows_runtime"), \
                 patch.object(core.importlib, "import_module", side_effect=self.importer((name, error))):
                with self.assertRaises(RuntimeError) as raised:
                    core.load_inference_dependencies()
            self.assertIn(name, str(raised.exception).lower())
            self.assertIn("requirements.txt", str(raised.exception))
            self.assertIs(raised.exception.__cause__, error)

    def test_missing_transitive_dependency_identifies_the_actual_missing_package(self):
        error = ModuleNotFoundError("No module named 'numpy'", name="numpy")
        with patch.object(core, "preload_windows_runtime"), \
             patch.object(core.importlib, "import_module", side_effect=self.importer(("torch", error))):
            with self.assertRaises(RuntimeError) as raised:
                core.load_inference_dependencies()
        message = str(raised.exception)
        self.assertIn("'numpy'", message)
        self.assertIn("PyTorch", message)
        self.assertIn("requirements.txt", message)
        self.assertIs(raised.exception.__cause__, error)

    def test_dll_failure_is_distinguished_from_an_uninstalled_package(self):
        error = OSError("[WinError 1114] c10.dll initialization failed")
        error.winerror = 1114
        with patch.object(core, "preload_windows_runtime"), \
             patch.object(core.importlib, "import_module", side_effect=self.importer(("torch", error))):
            with self.assertRaises(RuntimeError) as raised:
                core.load_inference_dependencies()
        message = str(raised.exception)
        self.assertIn("1114", message)
        self.assertIn("native libraries", message.lower())
        self.assertIn("Visual C++", message)
        self.assertIn("restart", message.lower())
        self.assertNotIn("No module named", message)
        self.assertIs(raised.exception.__cause__, error)

    def test_transformers_version_error_includes_actual_and_required_versions(self):
        self.transformers.__version__ = "4.50.0"
        with patch.object(core, "preload_windows_runtime"), \
             patch.object(core.importlib, "import_module", side_effect=self.importer()):
            with self.assertRaises(ValueError) as raised:
                core.load_inference_dependencies()
        self.assertIn("4.50.0", str(raised.exception))
        self.assertIn("4.51.3", str(raised.exception))
        self.assertIn("requirements.txt", str(raised.exception))

    def test_importing_core_does_not_prepare_runtime_or_import_ml_packages(self):
        def guarded_import(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"torch", "transformers"}:
                raise AssertionError("Chat startup must not load ML dependencies")
            return self.real_import(name, *args, **kwargs)

        with patch.object(runtime, "preload_windows_runtime", side_effect=AssertionError("CT2 not requested")), \
             patch("builtins.__import__", side_effect=guarded_import):
            namespace = runpy.run_path(core.__file__, run_name="_ct2_lazy_import_test")
        self.assertIn("CT2Adapter", namespace)


if __name__ == "__main__":
    unittest.main()
