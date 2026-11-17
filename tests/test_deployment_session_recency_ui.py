"""Dashboard contracts and isolated handler behavior for session-first paging.

No frontend dependencies or live services are required. The Node checks execute
the actual page/restart/selection expressions with state and mutation stubs;
source contracts cover the JSX wiring and unchanged historical detail display.
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "Orchestrator/ui/artifacts/dashboard/src"
SOURCE = (DASHBOARD / "components/DeploymentsTab.tsx").read_text(encoding="utf-8")


def _handler(name):
    match = re.search(rf"  const {name} = .*?\n  }};", SOURCE, re.DOTALL)
    if match is None:
        raise AssertionError(f"Missing handler: {name}")
    # These isolated handlers only annotate their deployment/boolean argument.
    return match.group().replace("dep: Deployment", "dep").replace("checked: boolean", "checked")


class TestDeploymentPageSourceContracts(unittest.TestCase):
    def test_no_show_all_or_age_hiding_remains(self):
        for removed in ("showAll", "setShowAll", "Show all", "show all", "Showing all",
                        "button-show-all", "isDefaultVisible", "THREE_MINUTES", "hiddenCount", "EyeOff"):
            self.assertNotIn(removed, SOURCE)
        self.assertIn("const pageDeployments = data?.deployments ?? [];", SOURCE)
        self.assertIn("{pageDeployments.map((dep) => {", SOURCE)
        self.assertNotIn("pageDeployments.filter", SOURCE)
        self.assertNotIn("pageDeployments.sort", SOURCE)
        self.assertNotIn("b.created_at - a.created_at", SOURCE)

    def test_timestamp_labels_use_session_clock_and_preserve_history_detail(self):
        self.assertIn("const sessionTimestamp = dep.started_at ?? dep.created_at;", SOURCE)
        self.assertIn("dep.started_at != null ? 'Session started' : 'Created'", SOURCE)
        self.assertIn("{timestampLabel}{' '}", SOURCE)
        self.assertIn("formatDistanceToNow(new Date(sessionTimestamp * 1000)", SOURCE)
        self.assertIn("title={`${timestampLabel}: ${new Date(sessionTimestamp * 1000).toISOString()}`}", SOURCE)
        detail = (DASHBOARD / "components/DeploymentDetailDialog.tsx").read_text(encoding="utf-8")
        self.assertIn('<Row label="Created">', detail)
        self.assertIn("new Date(dep.created_at * 1000)", detail)

    def test_filters_paging_and_page_selection_remain_wired(self):
        for contract in ("...(activeFilter !== 'all' ? { status: activeFilter } : {})",
                         "getListDeploymentsQueryKey(listParams)", "refetchInterval: 5000",
                         "data?.status_counts", "onClick={() => setActiveFilter(key)}",
                         "goToPage(currentPage - 1)", "goToPage(currentPage + 1)",
                         "pageDeployments.every", "pageDeployments.some",
                         "for (const dep of pageDeployments)", 'data-testid="button-bulk-delete"',
                         "button-redeploy-", "button-refresh-deployments"):
            self.assertIn(contract, SOURCE)
        self.assertIn("No deployments on page {currentPage}", SOURCE)

    def test_both_manual_success_paths_use_shared_navigation_and_invalidation(self):
        success = _handler("handleRestartSuccess")
        for contract in ("setActiveFilter('all');", "setPage(1);", "invalidateAll();"):
            self.assertIn(contract, success)
        for name in ("handleRestart", "handleRestartNow"):
            handler = _handler(name)
            on_success, on_error = handler.split("onError:", 1)
            self.assertIn("handleRestartSuccess();", on_success.split("onSuccess:", 1)[1])
            for forbidden in ("setPage(", "setActiveFilter(", "handleRestartSuccess("):
                self.assertNotIn(forbidden, on_error)
                self.assertNotIn(forbidden, handler.split("onSuccess:", 1)[0])
        # Shared navigation is invoked only by those two manual success paths.
        self.assertEqual(SOURCE.count("handleRestartSuccess();"), 2)
        invalidation = (DASHBOARD / "hooks/useQueryInvalidation.ts").read_text(encoding="utf-8")
        self.assertIn("first.startsWith('/api/deployments')", invalidation)
        self.assertIn("invalidateDeployments();", invalidation.split("const invalidateAll", 1)[1])


@unittest.skipUnless(shutil.which("node"), "Node is required for isolated UI handler execution")
class TestDeploymentPageRuntime(unittest.TestCase):
    def _node(self, code):
        result = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalidation_covers_all_pages_running_and_detail_queries(self):
        source = (DASHBOARD / "hooks/useQueryInvalidation.ts").read_text(encoding="utf-8")
        function = re.search(r"  const invalidateDeployments = .*?\n  };", source, re.DOTALL).group()
        function = function.replace("query: Query", "query")
        self._node("""
            const assert = require('node:assert/strict');
            let predicate;
            const queryClient = { invalidateQueries: options => { predicate = options.predicate; } };
        """ + function + """
            invalidateDeployments();
            for (const queryKey of [
                ['/api/deployments'],
                ['/api/deployments', { page: 1, page_size: 25 }],
                ['/api/deployments', { page: 3, status: 'completed' }],
                ['/api/deployments', { page: 1, page_size: 100, status: 'running' }],
                ['/api/deployments/dep-old'],
            ]) assert.equal(predicate({ queryKey }), true);
            for (const queryKey of [['/api/accounts'], ['/api/settings'], [null]])
                assert.equal(predicate({ queryKey }), false);
        """)

    def test_restart_success_follows_first_page_failure_preserves_navigation(self):
        code = "\n".join(_handler(name) for name in
                         ("handleRestartSuccess", "handleRestart", "handleRestartNow"))
        self._node("""
            const assert = require('node:assert/strict');
            let page, activeFilter, invalidations, target, callbacks;
            const setPage = value => { page = value; };
            const setActiveFilter = value => { activeFilter = value; };
            const invalidateAll = () => { invalidations++; };
            const setRestartNowTarget = value => { target = value; };
            const toast = () => {};
            const restartErrorMessage = () => 'failed';
            const restartDeployment = { mutate: (variables, options) => {
                assert.deepEqual(variables, { deploymentId: 'dep-old' });
                callbacks = options;
            }};
        """ + code + """
            for (const handler of [handleRestart, handleRestartNow]) {
                for (const filter of ['all', 'completed', 'running']) {
                    for (const success of [false, true]) {
                        page = 3; activeFilter = filter; invalidations = 0; target = 'dep-old';
                        handler({ deployment_id: 'dep-old', model_name: 'model' });
                        assert.equal(page, 3); assert.equal(activeFilter, filter);
                        assert.equal(invalidations, 0);
                        if (success) {
                            callbacks.onSuccess();
                            assert.equal(page, 1); assert.equal(activeFilter, 'all');
                            assert.equal(invalidations, 1);
                            if (handler === handleRestartNow) assert.equal(target, null);
                        } else {
                            callbacks.onError(new Error('upstream unavailable'));
                            assert.equal(page, 3); assert.equal(activeFilter, filter);
                            assert.equal(invalidations, 0); assert.equal(target, 'dep-old');
                        }
                    }
                }
            }
        """)

    def test_all_statuses_keep_server_order_and_select_all_is_page_scoped(self):
        page_expression = re.search(r"  const pageDeployments = [^;]+;", SOURCE).group()
        self._node("""
            const assert = require('node:assert/strict');
            const data = { deployments: ['created', 'queued', 'running', 'completed', 'stopped', 'error']
                .map((status, i) => ({ deployment_id: `dep-${i}`, notebook_status: status,
                    model_name: status, created_at: i, started_at: 100 - i })) };
        """ + page_expression + """
            assert.strictEqual(pageDeployments, data.deployments);
            assert.equal(pageDeployments.length, 6);
            assert.deepEqual(pageDeployments.map(d => d.deployment_id),
                ['dep-0', 'dep-1', 'dep-2', 'dep-3', 'dep-4', 'dep-5']);
            let selected = new Map([['prior-page', 'historical model']]);
            const setSelected = update => { selected = update(selected); };
        """ + _handler("toggleSelectAllVisible") + """
            toggleSelectAllVisible(true);
            assert.equal(selected.size, 7);
            for (const dep of pageDeployments) assert.equal(selected.get(dep.deployment_id), dep.model_name);
            toggleSelectAllVisible(false);
            assert.deepEqual([...selected.entries()], [['prior-page', 'historical model']]);
        """)

    def test_session_timestamp_zero_null_and_missing_label_behavior(self):
        expressions = "\n".join(re.search(rf"            const {name} = [^;]+;", SOURCE).group()
                                for name in ("sessionTimestamp", "timestampLabel"))
        fixtures = [(0, 0, "Session started"), (123, 123, "Session started"), (None, 456, "Created")]
        self._node("const assert = require('node:assert/strict');\n" +
                   f"for (const [started, expected, label] of {json.dumps(fixtures)}) {{\n" +
                   "const dep = { created_at: 456, started_at: started };\n" + expressions +
                   "\nassert.equal(sessionTimestamp, expected); assert.equal(timestampLabel, label); }\n" +
                   "{ const dep = { created_at: 456 };\n" + expressions +
                   "\nassert.equal(sessionTimestamp, 456); assert.equal(timestampLabel, 'Created'); }")
