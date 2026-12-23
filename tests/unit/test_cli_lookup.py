"""get fjobs / get pods — specs/fournos-cli.allium rules ListAllFJobs,
ListFJobsByOwner, ListAllExecutionPods, ListExecutionPodsFiltered, and the
FournosCli surface exposure contract (row columns).

Mine is the default scope: rows are filtered by the resolved owner unless
--all opts out; --owner always filters, whoever it names. The narrowing
filters (phases, clusters, since, project) compose with the owner scope.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fournos.cli import (
    CLUSTERLESS,
    CommandFailed,
    FailureReason,
    FJobFilters,
    JobPhase,
    PodPhase,
)
from fournos.cli.commands import get_fjob_row, list_fjob_rows, list_pod_rows
from fournos.core.constants import CLUSTERLESS_CLUSTER
from tests.unit.fakes import FakeCluster, make_fjob, make_invocation, make_pod


class TestListFJobs:
    def test_default_scope_is_mine(self):
        cluster = FakeCluster(
            fjobs=[
                make_fjob("mine-1", owner="alice"),
                make_fjob("bobs-1", owner="bob"),
                make_fjob("no-owner", owner=None),
            ]
        )
        rows = list_fjob_rows(cluster, make_invocation())
        assert [r.shown_name for r in rows] == ["mine-1"]

    def test_all_lists_every_job_in_namespace(self):
        cluster = FakeCluster(
            fjobs=[
                make_fjob("mine-1"),
                make_fjob("bobs-1", owner="bob"),
                make_fjob("elsewhere", namespace="other-ns"),
            ]
        )
        rows = list_fjob_rows(cluster, make_invocation(), all_jobs=True)
        assert sorted(r.shown_name for r in rows) == ["bobs-1", "mine-1"]

    def test_owner_filter_selects_that_owner(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("mine-1"), make_fjob("bobs-1", owner="bob")]
        )
        rows = list_fjob_rows(cluster, make_invocation(), owner_filter="bob")
        assert [r.shown_name for r in rows] == ["bobs-1"]

    def test_owner_filter_needs_no_identity(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("bobs-1", owner="bob"), make_fjob("mine-1")]
        )
        rows = list_fjob_rows(
            cluster, make_invocation(system_user=None), owner_filter="bob"
        )
        assert [r.shown_name for r in rows] == ["bobs-1"]

    def test_default_scope_with_unresolvable_owner_fails(self):
        cluster = FakeCluster(fjobs=[make_fjob("mine-1")])
        result = list_fjob_rows(cluster, make_invocation(system_user=None))
        assert isinstance(result, CommandFailed)
        assert result.reason is FailureReason.OWNER_UNRESOLVED
        assert "--owner" in (result.hint or "")
        assert "--all" in (result.hint or "")

    def test_all_scope_needs_no_identity(self):
        cluster = FakeCluster(fjobs=[make_fjob("bobs-1", owner="bob")])
        rows = list_fjob_rows(cluster, make_invocation(system_user=None), all_jobs=True)
        assert [r.shown_name for r in rows] == ["bobs-1"]

    def test_row_exposes_spec_columns(self):
        created = datetime.now(UTC) - timedelta(hours=2)
        cluster = FakeCluster(
            fjobs=[make_fjob("mine-1", created_at=created, phase=JobPhase.PENDING)]
        )
        (row,) = list_fjob_rows(cluster, make_invocation())
        assert row.shown_name == "mine-1"
        assert row.shown_owner == "alice"
        assert row.shown_phase is JobPhase.PENDING
        assert row.shown_cluster == "cluster-1"
        # derived age: about two hours, allow scheduling slack
        assert timedelta(hours=1.9) < row.shown_age < timedelta(hours=2.1)


class TestFJobFilters:
    """The narrowing filters of get fjobs — specs/fournos-cli.allium rules
    ListAllFJobs / ListFJobsByOwner / ListOneFJob predicate clauses."""

    @staticmethod
    def _cluster():
        return FakeCluster(
            fjobs=[
                make_fjob("running-1", phase=JobPhase.RUNNING, cluster="cluster-1"),
                make_fjob("failed-1", phase=JobPhase.FAILED, cluster="cluster-1"),
                make_fjob(
                    "clusterless-1",
                    phase=JobPhase.RUNNING,
                    cluster=CLUSTERLESS_CLUSTER,
                    clusterless=True,
                ),
                # a cluster job still waiting for admission: no cluster yet,
                # but not clusterless
                make_fjob("pending-1", phase=JobPhase.PENDING, cluster=None),
                make_fjob(
                    "old-succeeded",
                    phase=JobPhase.SUCCEEDED,
                    cluster="cluster-2",
                    created_at=datetime.now(UTC) - timedelta(days=8),
                ),
                make_fjob(
                    "proj-1",
                    phase=JobPhase.RUNNING,
                    cluster="cluster-2",
                    project="llmd",
                ),
            ]
        )

    def test_phase_filter(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(phases=frozenset({JobPhase.RUNNING})),
        )
        assert sorted(r.shown_name for r in rows) == [
            "clusterless-1",
            "proj-1",
            "running-1",
        ]

    def test_phase_flags_combine_with_or(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(phases=frozenset({JobPhase.RUNNING, JobPhase.FAILED})),
        )
        assert sorted(r.shown_name for r in rows) == [
            "clusterless-1",
            "failed-1",
            "proj-1",
            "running-1",
        ]

    def test_cluster_filter(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=("cluster-1",)),
        )
        assert sorted(r.shown_name for r in rows) == ["failed-1", "running-1"]

    def test_cluster_dash_selects_clusterless_jobs(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=(CLUSTERLESS,)),
        )
        assert [r.shown_name for r in rows] == ["clusterless-1"]

    def test_cluster_dash_matches_the_status_sentinel_alone(self):
        cluster = FakeCluster(fjobs=[make_fjob("sentinel-1", cluster=CLUSTERLESS_CLUSTER)])
        rows = list_fjob_rows(
            cluster,
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=(CLUSTERLESS,)),
        )
        assert [r.shown_name for r in rows] == ["sentinel-1"]

    def test_cluster_dash_matches_pre_admission_clusterless_jobs(self):
        # spec.clusterless with no status.cluster yet (not Admitted)
        cluster = FakeCluster(fjobs=[make_fjob("early-1", cluster=None, clusterless=True)])
        rows = list_fjob_rows(
            cluster,
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=(CLUSTERLESS,)),
        )
        assert [r.shown_name for r in rows] == ["early-1"]

    def test_cluster_dash_does_not_match_jobs_awaiting_a_cluster(self):
        # no cluster yet because admission hasn't happened — not clusterless
        cluster = FakeCluster(
            fjobs=[make_fjob("waiting-1", cluster=None, clusterless=False)]
        )
        rows = list_fjob_rows(
            cluster,
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=(CLUSTERLESS,)),
        )
        assert rows == []

    def test_cluster_dash_combines_with_named_clusters(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(clusters=(CLUSTERLESS, "cluster-2")),
        )
        assert sorted(r.shown_name for r in rows) == [
            "clusterless-1",
            "old-succeeded",
            "proj-1",
        ]

    def test_since_filter(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(since=datetime.now(UTC) - timedelta(days=1)),
        )
        assert "old-succeeded" not in [r.shown_name for r in rows]
        assert "running-1" in [r.shown_name for r in rows]

    def test_since_excludes_jobs_without_creation_time(self):
        bare = FakeCluster(
            fjobs=[make_fjob("no-ts", created_at=None, cluster="cluster-1")]
        )
        rows = list_fjob_rows(
            bare,
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(since=datetime.now(UTC) - timedelta(days=1)),
        )
        assert rows == []

    def test_project_filter(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(project="llmd"),
        )
        assert [r.shown_name for r in rows] == ["proj-1"]

    def test_filters_compose_with_owner_scope(self):
        cluster = FakeCluster(
            fjobs=[
                make_fjob("mine-running", phase=JobPhase.RUNNING),
                make_fjob("mine-failed", phase=JobPhase.FAILED),
                make_fjob("bobs-running", owner="bob", phase=JobPhase.RUNNING),
            ]
        )
        rows = list_fjob_rows(
            cluster,
            make_invocation(),
            filters=FJobFilters(phases=frozenset({JobPhase.RUNNING})),
        )
        assert [r.shown_name for r in rows] == ["mine-running"]

    def test_all_filters_intersect(self):
        rows = list_fjob_rows(
            self._cluster(),
            make_invocation(),
            all_jobs=True,
            filters=FJobFilters(
                phases=frozenset({JobPhase.RUNNING}),
                clusters=("cluster-2",),
                project="llmd",
            ),
        )
        assert [r.shown_name for r in rows] == ["proj-1"]

    def test_single_get_applies_the_same_predicates(self):
        result = get_fjob_row(
            self._cluster(),
            make_invocation(),
            "running-1",
            filters=FJobFilters(phases=frozenset({JobPhase.FAILED})),
        )
        assert isinstance(result, CommandFailed)
        assert result.reason is FailureReason.FJOB_NOT_FOUND

    def test_single_get_with_matching_filters_shows_the_job(self):
        result = get_fjob_row(
            self._cluster(),
            make_invocation(),
            "running-1",
            filters=FJobFilters(phases=frozenset({JobPhase.RUNNING})),
        )
        assert result.shown_name == "running-1"


class TestListPods:
    def test_default_scope_is_mine(self):
        cluster = FakeCluster(
            pods=[
                make_pod("mine-pod", job_name="job-a", owner_label="alice"),
                make_pod("bobs-pod", job_name="job-b", owner_label="bob"),
                make_pod("legacy-pod", job_name="job-c", owner_label=None),
                make_pod("other-ns-pod", namespace="other-ns"),
            ]
        )
        rows = list_pod_rows(cluster, make_invocation())
        assert [r.shown_name for r in rows] == ["mine-pod"]
        assert cluster.pod_call() == ("ns", None)

    def test_all_lists_every_pod_in_namespace(self):
        cluster = FakeCluster(
            pods=[
                make_pod("job-a-pod", job_name="job-a"),
                make_pod("other-ns-pod", namespace="other-ns"),
            ]
        )
        rows = list_pod_rows(cluster, make_invocation(), all_jobs=True)
        assert [r.shown_name for r in rows] == ["job-a-pod"]
        assert cluster.pod_call() == ("ns", None)

    def test_fjob_argument_scopes_by_job_name_label(self):
        cluster = FakeCluster(
            pods=[
                make_pod("job-a-pod", job_name="job-a"),
                make_pod("job-b-pod", job_name="job-b"),
            ]
        )
        rows = list_pod_rows(
            cluster, make_invocation(), fjob_name="job-a", all_jobs=True
        )
        assert [r.shown_name for r in rows] == ["job-a-pod"]
        assert cluster.pod_call() == ("ns", "job-a")

    def test_fjob_argument_and_default_mine_intersect(self):
        cluster = FakeCluster(
            pods=[
                make_pod("mine-a", job_name="job-a", owner_label="alice"),
                make_pod("bob-a", job_name="job-a", owner_label="bob"),
            ]
        )
        rows = list_pod_rows(cluster, make_invocation(), fjob_name="job-a")
        assert [r.shown_name for r in rows] == ["mine-a"]
        assert cluster.pod_call() == ("ns", "job-a")

    def test_unlabelled_pod_falls_back_to_fjob_owner(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("job-a", owner="alice")],
            pods=[make_pod("job-a-pod", job_name="job-a", owner_label=None)],
        )
        rows = list_pod_rows(cluster, make_invocation())
        assert [r.shown_name for r in rows] == ["job-a-pod"]
        assert rows[0].shown_owner == "alice"

    def test_unlabelled_pod_of_foreign_job_excluded_from_mine(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("job-b", owner="bob")],
            pods=[make_pod("job-b-pod", job_name="job-b", owner_label=None)],
        )
        assert list_pod_rows(cluster, make_invocation()) == []

    def test_owner_label_wins_over_fjob_owner(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("job-a", owner="bob")],
            pods=[make_pod("job-a-pod", job_name="job-a", owner_label="alice")],
        )
        (row,) = list_pod_rows(cluster, make_invocation())
        assert row.shown_owner == "alice"

    def test_all_shows_fallback_owner(self):
        cluster = FakeCluster(
            fjobs=[make_fjob("job-a", owner="alice")],
            pods=[make_pod("job-a-pod", job_name="job-a", owner_label=None)],
        )
        (row,) = list_pod_rows(cluster, make_invocation(), all_jobs=True)
        assert row.shown_owner == "alice"

    def test_default_scope_with_unresolvable_owner_fails(self):
        cluster = FakeCluster(pods=[make_pod("job-a-pod", job_name="job-a")])
        result = list_pod_rows(cluster, make_invocation(system_user=None))
        assert isinstance(result, CommandFailed)
        assert result.reason is FailureReason.OWNER_UNRESOLVED

    def test_all_scope_with_fjob_needs_no_identity(self):
        cluster = FakeCluster(
            pods=[
                make_pod("job-a-pod", job_name="job-a", owner_label=None),
                make_pod("job-b-pod", job_name="job-b"),
            ]
        )
        rows = list_pod_rows(
            cluster,
            make_invocation(system_user=None),
            fjob_name="job-a",
            all_jobs=True,
        )
        assert [r.shown_name for r in rows] == ["job-a-pod"]

    def test_row_exposes_spec_columns(self):
        started = datetime.now(UTC) - timedelta(minutes=30)
        cluster = FakeCluster(
            pods=[
                make_pod("job-a-pod", job_name="job-a", started_at=started, restarts=2)
            ]
        )
        (row,) = list_pod_rows(cluster, make_invocation())
        assert row.shown_name == "job-a-pod"
        assert row.shown_fjob == "job-a"
        assert row.shown_owner == "alice"
        assert row.shown_status is PodPhase.RUNNING
        assert row.shown_restarts == 2
        assert timedelta(minutes=29) < row.shown_age < timedelta(minutes=31)
