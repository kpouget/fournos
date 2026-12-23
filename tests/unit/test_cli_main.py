"""CLI surface wiring — specs/fournos-cli.allium surface FournosCli.

Verifies the argparse boundary matches the surface's provides contract
(single-job get, watch flags) and the config file contract
(~/.config/fournos/fournos-cli.yaml with owner, namespace, kubeconfig keys).
"""

from __future__ import annotations

import argparse
import subprocess
import urllib3
from pathlib import Path
from types import SimpleNamespace

from kubernetes.client import ApiException

from fournos.cli.commands import parse_ref, resolve_fjob_name
from fournos.cli.main import (
    DEFAULT_CONFIG_FILE,
    _api_error,
    _build_invocation,
    _connection_error,
    _fjob_filters,
    _load_config_file,
    _parse_since,
    _run_oc,
    build_parser,
    main,
)
from fournos.cli.model import CommandFailed, FailureReason
from fournos.core.constants import Phase

from tests.unit.fakes import make_invocation


def _write_kubeconfig(path: Path, namespace: str) -> None:
    path.write_text(
        f"""
apiVersion: v1
kind: Config
current-context: ctx
contexts:
- name: ctx
  context:
    cluster: c
    namespace: {namespace}
    user: u
clusters:
- name: c
  cluster:
    server: https://example.com
users:
- name: u
  user: {{}}
"""
    )


class TestParserSurface:
    def test_get_fjobs_accepts_single_job_positional(self):
        args = build_parser().parse_args(["get", "fjobs", "myjob"])
        assert args.fjob == "myjob"
        assert args.all is False

    def test_get_fjobs_all_flag(self):
        args = build_parser().parse_args(["get", "fjobs", "--all", "-w"])
        assert args.all is True
        assert args.watch is True

    def test_get_fjob_singular_is_the_same_command(self):
        args = build_parser().parse_args(["get", "fjob"])
        assert args.resource == "fjob"
        assert args.func is build_parser().parse_args(["get", "fjobs"]).func

    def test_phase_flags_collect(self):
        args = build_parser().parse_args(["get", "fjobs", "--running", "--failed"])
        assert args.phases == [Phase.RUNNING, Phase.FAILED]

    def test_phase_flag_for_every_phase(self):
        from fournos.core.constants import Phase as AllPhases

        for phase in AllPhases:
            args = build_parser().parse_args(
                ["get", "fjobs", f"--{phase.value.lower()}"]
            )
            assert args.phases == [phase]

    def test_cluster_flag_is_repeatable(self):
        args = build_parser().parse_args(
            ["get", "fjobs", "--cluster", "cluster-1", "--cluster", "-"]
        )
        assert args.cluster == ["cluster-1", "-"]

    def test_project_flag(self):
        args = build_parser().parse_args(["get", "fjobs", "--project", "llmd"])
        assert args.project == "llmd"

    def test_filters_default_to_empty(self):
        args = build_parser().parse_args(["get", "fjobs"])
        assert _fjob_filters(args) is None

    def test_filters_collect_all_flags(self):
        args = build_parser().parse_args(
            [
                "get",
                "fjobs",
                "--running",
                "--cluster",
                "cluster-1",
                "--since",
                "2d",
                "--project",
                "llmd",
            ]
        )
        filters = _fjob_filters(args)
        assert filters is not None
        assert filters.phases == {Phase.RUNNING}
        assert filters.clusters == ("cluster-1",)
        assert filters.since is not None
        assert filters.project == "llmd"

    def test_get_fjobs_watch_defaults_off(self):
        args = build_parser().parse_args(["get", "fjobs"])
        assert args.watch is False
        assert args.all is False

    def test_get_pods_all_flag(self):
        args = build_parser().parse_args(["get", "pods", "--all"])
        assert args.all is True

    def test_get_pods_watch_flag(self):
        args = build_parser().parse_args(["get", "pods", "-w"])
        assert args.watch is True
        assert args.all is False

    def test_fjob_prefix_is_stripped(self):
        assert parse_ref("fjob/myjob") == ("fjob", "myjob")
        assert parse_ref("fjobs/myjob") == ("fjob", "myjob")
        assert parse_ref("fj/myjob") == ("fjob", "myjob")
        assert parse_ref("myjob") == ("fjob", "myjob")

    def test_pod_prefix_is_recognised(self):
        assert parse_ref("pod/my-pod") == ("pod", "my-pod")
        assert parse_ref("pods/my-pod") == ("pod", "my-pod")

    def test_unknown_prefix_is_invalid(self):
        # a slash must never reach a cluster request: the API server reads
        # it as a subresource and answers 403 instead of 404
        assert parse_ref("deploy/myjob") == ("invalid", "deploy/myjob")
        assert parse_ref("fjob/") == ("fjob", "")


class TestFjobNameResolution:
    def test_bare_and_prefixed_names_resolve(self):
        inv = make_invocation()
        assert resolve_fjob_name(inv, "job-a") == "job-a"
        assert resolve_fjob_name(inv, "fjob/job-a") == "job-a"

    def test_pod_ref_is_rejected_outside_logs(self):
        inv = make_invocation()
        result = resolve_fjob_name(inv, "pod/my-pod")
        assert isinstance(result, CommandFailed)
        assert result.reason is FailureReason.INVALID_NAME
        assert "logs" in (result.hint or "")

    def test_unknown_prefix_is_rejected(self):
        inv = make_invocation()
        result = resolve_fjob_name(inv, "deploy/myjob")
        assert isinstance(result, CommandFailed)
        assert result.reason is FailureReason.INVALID_NAME


class TestApiErrorHandling:
    """A rejected (403) or failed cluster request — one line, no traceback."""

    @staticmethod
    def _args():
        return build_parser().parse_args(["get", "fjobs"])

    def test_forbidden_prints_one_line_with_server_message(self, capsys):
        exc = ApiException(
            status=403,
            reason="Forbidden",
            body='{"kind":"Status","status":"Failure","message":"fournosjobs.fournos.dev is forbidden: User \\"u\\" cannot list resource in the namespace \\"ns\\""}',
        )
        code = _api_error(self._args(), exc)
        assert code == 1
        err = capsys.readouterr().err
        assert "error: forbidden" in err
        assert "cannot list resource" in err
        assert "Traceback" not in err

    def test_other_api_error_is_cluster_error(self, capsys):
        exc = ApiException(status=500, reason="Internal Server Error")
        code = _api_error(self._args(), exc)
        assert code == 1
        assert "error: cluster error" in capsys.readouterr().err


class TestConnectionErrorHandling:
    """An unreachable cluster (VPN down, DNS failure) — one line, no traceback."""

    @staticmethod
    def _dns_failure(host: str = "api.ocp4.intlab.redhat.com"):
        # what urllib3 raises when the API server host doesn't resolve
        pool = SimpleNamespace(host=host, port=6443)
        reason = urllib3.exceptions.NameResolutionError(
            host, None, OSError(-2, "Name or service not known")
        )
        return urllib3.exceptions.MaxRetryError(
            pool, "/apis/fournos.dev/v1/...", reason
        )

    @staticmethod
    def _args():
        return build_parser().parse_args(["logs", "fjob/myjob"])

    def test_dns_failure_is_one_line_cluster_error(self, capsys):
        code = _connection_error(self._args(), self._dns_failure())
        assert code == 1
        err = capsys.readouterr().err
        assert "error: cluster error" in err
        assert "cannot reach the cluster API server 'api.ocp4.intlab.redhat.com'" in err
        assert "name resolution failed" in err
        assert "Traceback" not in err

    def test_hint_points_at_the_network(self, capsys):
        _connection_error(self._args(), self._dns_failure())
        assert "check your network/VPN connection" in capsys.readouterr().err

    def test_timeout_reason_is_named(self, capsys):
        pool = SimpleNamespace(host="api.example.com", port=6443)
        reason = urllib3.exceptions.TimeoutError("Read timed out.")
        exc = urllib3.exceptions.MaxRetryError(pool, "/apis/...", reason)
        code = _connection_error(self._args(), exc)
        assert code == 1
        err = capsys.readouterr().err
        assert "connection timed out" in err
        assert "api.example.com" in err

    def test_error_without_pool_is_still_clean(self, capsys):
        # e.g. ProtocolError raised mid-stream: no pool, no reason
        exc = urllib3.exceptions.ProtocolError("Connection aborted.")
        code = _connection_error(self._args(), exc)
        assert code == 1
        err = capsys.readouterr().err
        assert "error: cluster error" in err
        assert "Traceback" not in err

    def test_main_maps_urllib3_errors_to_connection_error(self, capsys, monkeypatch):
        """main() catches what escapes the kubernetes client and prints one line."""
        from fournos.cli import main as main_module

        def unreachable(*_args, **_kwargs):
            raise self._dns_failure()

        monkeypatch.setattr(main_module, "KubeClusterClient", unreachable)
        code = main(["logs", "myjob"])
        assert code == 1
        err = capsys.readouterr().err
        assert "error: cluster error" in err
        assert "Traceback" not in err

    def test_common_flags_accepted_before_subcommand(self):
        args = build_parser().parse_args(
            [
                "--kubeconfig",
                "/tmp/kc",
                "--config",
                "/tmp/cfg",
                "-n",
                "ns",
                "--owner",
                "alice",
                "get",
                "fjobs",
            ]
        )
        assert args.kubeconfig == "/tmp/kc"
        assert args.config == "/tmp/cfg"
        assert args.namespace == "ns"
        assert args.owner == "alice"
        assert args.command == "get"

    def test_common_flags_accepted_after_subcommand(self):
        args = build_parser().parse_args(
            ["get", "fjobs", "--kubeconfig", "/tmp/kc", "-n", "ns"]
        )
        assert args.kubeconfig == "/tmp/kc"
        assert args.namespace == "ns"

    def test_flag_after_subcommand_wins_over_before(self):
        args = build_parser().parse_args(
            [
                "--kubeconfig",
                "/tmp/before",
                "get",
                "fjobs",
                "--kubeconfig",
                "/tmp/after",
            ]
        )
        assert args.kubeconfig == "/tmp/after"

    def test_common_flags_default_when_absent(self):
        args = build_parser().parse_args(["get", "fjobs"])
        assert args.kubeconfig is None
        assert args.namespace is None
        assert args.owner is None
        assert args.config == str(DEFAULT_CONFIG_FILE)


class TestOcPassthrough:
    """`fournos oc <args>` — specs/fournos-cli.allium rule OcPassthrough.

    Args after `oc` reach oc verbatim; the CLI prepends -n <resolved
    namespace> and exports KUBECONFIG, so oc lands where fnos lands."""

    def test_args_after_oc_are_captured_verbatim(self):
        args = build_parser().parse_args(["oc", "get", "pods", "-n", "other"])
        assert args.oc_args == ["get", "pods", "-n", "other"]

    def test_flags_after_oc_are_not_intercepted_by_fournos(self):
        args = build_parser().parse_args(
            ["oc", "get", "pods", "--all-namespaces", "--kubeconfig", "/tmp/x"]
        )
        assert args.oc_args == [
            "get",
            "pods",
            "--all-namespaces",
            "--kubeconfig",
            "/tmp/x",
        ]

    def test_common_flags_before_oc_still_resolve_the_context(self):
        args = build_parser().parse_args(["-n", "ns", "oc", "get", "pods"])
        assert args.namespace == "ns"
        assert args.oc_args == ["get", "pods"]

    @staticmethod
    def _recording_run(monkeypatch, returncode=0):
        recorded = {}

        class Completed:
            pass

        def fake_run(cmd, env=None):
            recorded["cmd"] = cmd
            recorded["env"] = env
            completed = Completed()
            completed.returncode = returncode
            return completed

        monkeypatch.setattr(subprocess, "run", fake_run)
        return recorded

    def test_runs_oc_in_the_resolved_namespace_and_kubeconfig(self, monkeypatch):
        recorded = self._recording_run(monkeypatch)
        args = build_parser().parse_args(
            ["-n", "ns", "--kubeconfig", "/tmp/kc", "oc", "get", "pods"]
        )
        assert _run_oc(args) == 0
        assert recorded["cmd"] == ["oc", "-n", "ns", "get", "pods"]
        assert recorded["env"]["KUBECONFIG"] == "/tmp/kc"

    def test_oc_exit_code_passes_through(self, monkeypatch):
        self._recording_run(monkeypatch, returncode=2)
        args = build_parser().parse_args(["oc", "get", "pods"])
        assert _run_oc(args) == 2

    def test_missing_oc_is_a_clean_error(self, monkeypatch, capsys):
        def missing(*_a, **_k):
            raise FileNotFoundError("oc")

        monkeypatch.setattr(subprocess, "run", missing)
        args = build_parser().parse_args(["oc", "get", "pods"])
        assert _run_oc(args) == 127
        err = capsys.readouterr().err
        assert "error: oc not found on PATH" in err
        assert "Traceback" not in err


class TestSinceParsing:
    """--since grammar: 'today' (local midnight) or <N><d|h|m|s> ago."""

    def test_today_is_local_midnight(self):
        from datetime import datetime

        parsed = _parse_since("today")
        now = datetime.now().astimezone()
        assert parsed <= now
        assert parsed == now.replace(hour=0, minute=0, second=0, microsecond=0)
        assert parsed == parsed.replace(hour=0, minute=0, second=0, microsecond=0)

    def test_duration_subtracts_from_now(self):
        from datetime import datetime, timedelta

        before = datetime.now().astimezone()
        parsed = _parse_since("2d")
        after = datetime.now().astimezone()
        assert before - timedelta(days=2) - timedelta(seconds=1) <= parsed
        assert parsed <= after - timedelta(days=2) + timedelta(seconds=1)

    def test_accepts_hours_minutes_seconds(self):
        assert _parse_since("12h").hour is not None
        assert _parse_since("90m") is not None
        assert _parse_since("30s") is not None

    def test_is_case_insensitive(self):
        assert _parse_since("12H") is not None

    def test_invalid_value_raises_argument_type_error(self):
        import pytest

        with pytest.raises(argparse.ArgumentTypeError, match="today"):
            _parse_since("yesterday")
        with pytest.raises(argparse.ArgumentTypeError, match="2"):
            _parse_since("2w")
        with pytest.raises(argparse.ArgumentTypeError, match="12"):
            _parse_since("12")

    def test_invalid_since_is_a_usage_error(self, capsys):
        import pytest

        with pytest.raises(SystemExit) as excinfo:
            build_parser().parse_args(["get", "fjobs", "--since", "two days"])
        assert excinfo.value.code == 2
        assert "invalid value 'two days'" in capsys.readouterr().err


class TestConfigFile:
    def test_default_config_path_is_xdg_fournos(self):
        assert DEFAULT_CONFIG_FILE == (
            Path.home() / ".config" / "fournos" / "fournos-cli.yaml"
        )

    def test_loads_owner_namespace_kubeconfig_keys(self, tmp_path):
        cfg = tmp_path / "fournos-cli.yaml"
        cfg.write_text("owner: alice\nnamespace: bench\nkubeconfig: /tmp/kube\n")
        loaded = _load_config_file(cfg)
        assert loaded == {
            "owner": "alice",
            "namespace": "bench",
            "kubeconfig": "/tmp/kube",
        }

    def test_missing_file_returns_empty(self, tmp_path):
        assert _load_config_file(tmp_path / "nope.yaml") == {}

    def test_non_mapping_file_returns_empty(self, tmp_path):
        cfg = tmp_path / "bad.yaml"
        cfg.write_text("- just\n- a\n- list\n")
        assert _load_config_file(cfg) == {}

    def test_context_namespace_comes_from_resolved_kubeconfig(
        self, tmp_path, monkeypatch
    ):
        """The context namespace must be read from the kubeconfig that will
        actually be used (flag > config file > client default), not from
        $KUBECONFIG when the config file supplies the kubeconfig."""
        file_kc = tmp_path / "file-kubeconfig"
        env_kc = tmp_path / "env-kubeconfig"
        _write_kubeconfig(file_kc, namespace="ns-from-file")
        _write_kubeconfig(env_kc, namespace="ns-from-env")

        cfg = tmp_path / "fournos-cli.yaml"
        cfg.write_text(f"kubeconfig: {file_kc}\n")

        monkeypatch.setenv("KUBECONFIG", str(env_kc))
        monkeypatch.delenv("FOURNOS_WORKLOAD_NAMESPACE", raising=False)
        monkeypatch.delenv("FOURNOS_OWNER", raising=False)

        args = build_parser().parse_args(["get", "fjobs", "--config", str(cfg)])
        invocation = _build_invocation(args)

        assert invocation.resolved_kubeconfig == str(file_kc)
        assert invocation.context_namespace == "ns-from-file"
        assert invocation.resolved_namespace == "ns-from-file"

    def test_context_namespace_comes_from_kubeconfig_flag(self, tmp_path, monkeypatch):
        flag_kc = tmp_path / "flag-kubeconfig"
        env_kc = tmp_path / "env-kubeconfig"
        _write_kubeconfig(flag_kc, namespace="ns-from-flag")
        _write_kubeconfig(env_kc, namespace="ns-from-env")

        monkeypatch.setenv("KUBECONFIG", str(env_kc))
        monkeypatch.delenv("FOURNOS_WORKLOAD_NAMESPACE", raising=False)
        monkeypatch.delenv("FOURNOS_OWNER", raising=False)

        args = build_parser().parse_args(["get", "fjobs", "--kubeconfig", str(flag_kc)])
        invocation = _build_invocation(args)

        assert invocation.resolved_kubeconfig == str(flag_kc)
        assert invocation.context_namespace == "ns-from-flag"
