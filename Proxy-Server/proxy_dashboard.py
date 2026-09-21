"""
proxy_dashboard.py
================================================================================
Live status UI (/dashboard) HTML rendering and metrics viewer.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import Depends, HTTPException
from fastapi.responses import HTMLResponse

from proxy_config import CONFIG, require_proxy_shared_secret
from proxy_workers import REGISTRY, WorkerRegistry, WorkerState


def render_dashboard_html(workers: List[WorkerState], total_queue: int,
                          total_in_flight: int, refresh_seconds: int = 5) -> str:
    online_count = sum(1 for w in workers if w.is_online())
    html = f"""
    <html><head>
    <title>Multi-Worker Proxy Dashboard</title>
    <style>
        body {{ font-family: monospace; background:#0d1117; color:#c9d1d9; padding:2rem; }}
        .ok {{ color:#3fb950; }} .bad {{ color:#f85149; }}
        table {{ border-collapse: collapse; width: 100%; }}
        td, th {{ padding: 6px 12px; text-align:left; border-bottom: 1px solid #21262d; }}
        th {{ color: #8b949e; text-transform: uppercase; font-size: 0.8em; }}
        .summary td {{ padding: 4px 12px; }}
        h2 {{ margin-bottom: 0.2em; }}
        .sub {{ color: #8b949e; margin-top:0; }}
        .kill-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
        }}
        .kill-btn:hover {{ background:#da3633; }}
        .kill-btn:disabled {{ background:#6e2c2a; cursor:default; }}
        .ctx-input {{
            width: 90px; background:#0d1117; color:#c9d1d9; border:1px solid #30363d;
            border-radius:4px; padding:3px 6px; font-family: monospace; font-size:0.85em;
        }}
        .ctx-btn {{
            background:#238636; color:#fff; border:none; border-radius:4px;
            padding:4px 10px; cursor:pointer; font-family: monospace; font-size:0.85em;
            margin-left: 4px;
        }}
        .ctx-btn:hover {{ background:#2ea043; }}
        .kill-all-btn {{
            background:#f85149; color:#fff; border:none; border-radius:4px;
            padding:8px 16px; cursor:pointer; font-family: monospace; font-size:0.95em;
            margin-top: 0.5em;
        }}
        .kill-all-btn:hover {{ background:#da3633; }}
        #status-msg {{ color:#8b949e; margin-left: 1em; }}
        .worker-row {{ cursor: pointer; }}
        .worker-row:hover {{ background: #161b22; }}
        #detail-overlay {{
            display:none; position:fixed; inset:0; background:rgba(0,0,0,0.6);
            z-index: 10;
        }}
        #detail-dialog {{
            display:none; position:fixed; top:8%; left:50%; transform:translateX(-50%);
            width:min(760px, 90vw); max-height:80vh; overflow-y:auto;
            background:#0d1117; border:1px solid #30363d; border-radius:8px;
            padding:1.5rem; z-index:11;
        }}
        #detail-dialog h3 {{ margin-top:0; }}
        #detail-dialog .close-btn {{
            float:right; background:none; border:none; color:#8b949e;
            font-size:1.2em; cursor:pointer;
        }}
        #detail-dialog table {{ margin-top: 0.5em; }}
        #detail-dialog td:first-child {{ color:#8b949e; white-space:nowrap; }}
        .sig-ok {{ color:#3fb950; }} .sig-bad {{ color:#f85149; }} .sig-warn {{ color:#d29922; }}
        .job-block {{ border-top: 1px solid #21262d; margin-top: 1em; padding-top: 0.8em; }}
    </style></head><body>
    <h2>GGUF Kaggle Multi-Worker Proxy Dashboard</h2>
    <p class="sub">{online_count}/{len(workers)} workers online &middot;
       total queue depth {total_queue} &middot; total in-flight {total_in_flight}</p>
    <table>
      <tr>
        <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
        <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
        <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
      </tr>
      <tr><td colspan="12">Loading...</td></tr>
    </table>
    <button class="kill-all-btn" onclick="killAll()">Kill ALL Workers</button>
    <span id="status-msg"></span>

    <div id="detail-overlay" onclick="closeDetail()"></div>
    <div id="detail-dialog">
        <button class="close-btn" onclick="closeDetail()">&times;</button>
        <h3 id="detail-title">Worker detail</h3>
        <div id="detail-body">Loading…</div>
    </div>

    <script>
        const refreshSeconds = {refresh_seconds};

        document.addEventListener("DOMContentLoaded", () => {{
            updateDashboard();
        }});

        async function updateDashboard() {{
            try {{
                const resp = await fetch('/health');
                if (!resp.ok) return;
                const data = await resp.json();

                const onlineCount = data.workers.filter(w => w.online).length;
                const sub = document.querySelector('.sub');
                if (sub) {{
                    sub.innerHTML = `${{onlineCount}}/${{data.workers.length}} workers online &middot; ` +
                                    `total queue depth ${{data.queue_depth}} &middot; total in-flight ${{data.in_flight_jobs}}`;
                }}

                const tbody = document.querySelector('table');
                if (!tbody) return;

                if (data.workers.length === 0) {{
                    tbody.innerHTML = `
                      <tr>
                        <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
                        <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
                        <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
                      </tr>
                      <tr><td colspan="12">No workers have registered yet.</td></tr>
                    `;
                    return;
                }}

                const headerHtml = `
                  <tr>
                    <th>Worker ID</th><th>Online</th><th>Transport</th><th>Status</th>
                    <th>Current Model</th><th>Context Size (n_ctx)</th><th>Known Models</th><th>In-Flight</th>
                    <th>Queue</th><th>GPU</th><th>Last HB (s)</th><th>Action</th>
                  </tr>
                `;

                let rowsHtml = '';
                const sortedWorkers = data.workers.sort((a, b) => a.worker_id.localeCompare(b.worker_id));

                for (const snap of sortedWorkers) {{
                    const statusClass = snap.online ? "ok" : "bad";
                    const gpu = snap.gpu_stats || {{}};
                    const gpuStr = gpu.total_mb ? `${{gpu.used_mb || '?'}}/${{gpu.total_mb}} MB (${{gpu.utilization_percent || '?'}}%)` : "—";
                    const nCtxStr = snap.n_ctx ? snap.n_ctx.toLocaleString() : "—";
                    const wid = snap.worker_id;
                    const knownModels = snap.known_models.join(', ') || '(none reported yet)';

                    let currentInputValue = '';
                    const existingInput = document.getElementById(`ctx-input-${{wid}}`);
                    if (existingInput) {{
                        currentInputValue = existingInput.value;
                    }}

                    rowsHtml += `
                      <tr class="worker-row" onclick="showDetail('${{wid}}')">
                        <td>${{wid}}</td>
                        <td class="${{statusClass}}">${{snap.online}}</td>
                        <td>${{snap.transport}}</td>
                        <td>${{snap.status}}</td>
                        <td>${{snap.current_model || '—'}}</td>
                        <td onclick="event.stopPropagation()">
                          <input type="number" class="ctx-input" id="ctx-input-${{wid}}"
                                 placeholder="${{nCtxStr}}" min="1" step="1" value="${{currentInputValue}}" />
                          <button class="ctx-btn" onclick="setContext('${{wid}}')">Set</button>
                        </td>
                        <td>${{knownModels}}</td>
                        <td>${{snap.in_flight_jobs}}</td>
                        <td>${{snap.queue_depth}}</td>
                        <td>${{gpuStr}}</td>
                        <td>${{snap.last_heartbeat_age_seconds !== null ? snap.last_heartbeat_age_seconds : 'null'}}</td>
                        <td><button class="kill-btn" onclick="event.stopPropagation(); killWorker('${{wid}}')">Kill</button></td>
                      </tr>
                    `;
                }}

                const activeElement = document.activeElement;
                let activeId = null;
                let selectionStart = null;
                let selectionEnd = null;
                if (activeElement && activeElement.tagName === 'INPUT') {{
                    activeId = activeElement.id;
                    try {{
                        selectionStart = activeElement.selectionStart;
                        selectionEnd = activeElement.selectionEnd;
                    }} catch (e) {{}}
                }}

                tbody.innerHTML = headerHtml + rowsHtml;

                if (activeId) {{
                    const restoredInput = document.getElementById(activeId);
                    if (restoredInput) {{
                        restoredInput.focus();
                        try {{
                            if (selectionStart !== null && selectionEnd !== null) {{
                                restoredInput.setSelectionRange(selectionStart, selectionEnd);
                            }}
                        }} catch (e) {{}}
                    }}
                }}
            }} catch (e) {{
                console.error("Dashboard update failed:", e);
            }}
        }}

        async function killWorker(workerId) {{
            if (!confirm('Kill worker "' + workerId + '"? This empties its entire ' +
                         'queue, fails every job it currently owns, and hard-resets ' +
                         'its runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/kill', {{
                    method: 'POST'
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Killed ' + workerId + ' (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function setContext(workerId) {{
            const input = document.getElementById('ctx-input-' + workerId);
            const nCtx = parseInt(input.value, 10);
            if (!nCtx || nCtx <= 0) {{
                alert('Enter a positive context size (number of tokens) first.');
                return;
            }}
            if (!confirm('Reload worker "' + workerId + '" with n_ctx=' + nCtx + '? ' +
                         'This will safely finish any job it is currently running, ' +
                         'then reload the model with the new context size.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Setting context size for ' + workerId + '...';
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(workerId) + '/set-context', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ n_ctx: nCtx }})
                }});
                const data = await resp.json();
                if (!resp.ok) {{
                    msg.textContent = 'Error: ' + (data.detail || resp.statusText);
                    return;
                }}
                msg.textContent = 'Context size for ' + workerId + ' set to ' + nCtx + '.';
                input.value = '';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        async function killAll() {{
            if (!confirm('Kill ALL workers? This empties every queue, fails every ' +
                         'in-flight job across the whole fleet, and hard-resets every ' +
                         'runner subprocess. This cannot be undone.')) {{
                return;
            }}
            const msg = document.getElementById('status-msg');
            msg.textContent = 'Killing all workers...';
            try {{
                const resp = await fetch('/kill-all');
                const data = await resp.json();
                msg.textContent = 'Killed all workers (' + data.jobs_cancelled + ' jobs cancelled).';
                await updateDashboard();
            }} catch (e) {{
                msg.textContent = 'Request failed: ' + e;
            }}
        }}

        let detailOpen = false;
        let detailWorkerId = null;
        let detailPollTimer = null;

        function fmtAge(seconds) {{
            if (seconds === null || seconds === undefined) return 'never';
            return seconds.toFixed(1) + 's ago';
        }}

        function renderJob(job) {{
            const age = job.age_seconds ?? 0;
            const streamActiveCls = job.stream_response_active ? 'sig-ok' : 'sig-warn';
            let pingCls = 'sig-warn';
            if (job.last_ping_ok_age_seconds !== null && job.last_ping_ok_age_seconds !== undefined) {{
                pingCls = job.last_ping_ok_age_seconds < 5 ? 'sig-ok' : 'sig-bad';
            }} else if (job.stream_response_active && age > 5) {{
                pingCls = 'sig-bad';
            }}
            const genExitCls = job.generator_exit_at ? 'sig-warn' : '';
            const disconnCls = job.last_is_disconnected_result ? 'sig-bad'
                              : (job.last_is_disconnected_result === false ? 'sig-ok' : '');
            return `
                <div class="job-block">
                  <table>
                    <tr><td>Job ID</td><td>${{job.job_id}}</td></tr>
                    <tr><td>Kind / streaming</td><td>${{job.kind}} / ${{job.stream}}</td></tr>
                    <tr><td>Age</td><td>${{age.toFixed(1)}}s</td></tr>
                    <tr><td>Done / abandoned / cancel requested</td>
                        <td>${{job.done}} / ${{job.abandoned}} / ${{job.cancel_requested}}</td></tr>
                    <tr><td>Stream receiver connected</td>
                        <td class="${{streamActiveCls}}">${{job.stream_response_active}}
                        ${{job.stream_response_active ? '' : '(not streaming yet, or non-streaming job)'}}</td></tr>
                    <tr><td>Pings sent / ok / failed</td>
                        <td>${{job.stream_ping_sent_count}} / ${{job.stream_ping_ok_count}} / ${{job.stream_ping_failed_count}}</td></tr>
                    <tr><td>Last ping ok</td>
                        <td class="${{pingCls}}">${{fmtAge(job.last_ping_ok_age_seconds)}}</td></tr>
                    <tr><td>Last ping failed</td><td>${{job.last_ping_failed_at ? 'yes, at ' + new Date(job.last_ping_failed_at * 1000).toLocaleTimeString() : 'no'}}</td></tr>
                    <tr><td>GeneratorExit fired</td>
                        <td class="${{genExitCls}}">${{job.generator_exit_at ? fmtAge(job.generator_exit_age_seconds) : 'no'}}</td></tr>
                    <tr><td>Last is_disconnected() check</td>
                        <td class="${{disconnCls}}">${{job.last_is_disconnected_result === null || job.last_is_disconnected_result === undefined ? 'never checked' : (job.last_is_disconnected_result + ', ' + fmtAge(job.last_is_disconnected_check_age_seconds))}}</td></tr>
                    <tr><td>Last token activity (from worker)</td><td>${{fmtAge(job.last_activity_age_seconds)}}</td></tr>
                    <tr><td>Last successful write (to client)</td><td>${{fmtAge(job.last_client_write_age_seconds)}}</td></tr>
                  </table>
                </div>`;
        }}

        async function refreshDetail() {{
            if (!detailOpen || !detailWorkerId) return;
            try {{
                const resp = await fetch('/worker/' + encodeURIComponent(detailWorkerId) + '/detail');
                if (!resp.ok) {{
                    document.getElementById('detail-body').textContent = 'Worker no longer found.';
                    return;
                }}
                const data = await resp.json();
                const body = document.getElementById('detail-body');
                if (!data.jobs.length) {{
                    body.innerHTML = '<p>No jobs (queued or in-flight) currently tracked for this worker.</p>';
                    return;
                }}
                body.innerHTML = data.jobs.map(renderJob).join('');
            }} catch (e) {{
                document.getElementById('detail-body').textContent = 'Fetch failed: ' + e;
            }}
        }}

        function showDetail(workerId) {{
            detailOpen = true;
            detailWorkerId = workerId;
            document.getElementById('detail-title').textContent = 'Worker: ' + workerId;
            document.getElementById('detail-overlay').style.display = 'block';
            document.getElementById('detail-dialog').style.display = 'block';
            refreshDetail();
            detailPollTimer = setInterval(refreshDetail, 1000);
        }}

        function closeDetail() {{
            detailOpen = false;
            detailWorkerId = null;
            document.getElementById('detail-overlay').style.display = 'none';
            document.getElementById('detail-dialog').style.display = 'none';
            if (detailPollTimer) {{
                clearInterval(detailPollTimer);
                detailPollTimer = null;
            }}
        }}

        setInterval(() => {{
            if (!detailOpen) {{
                updateDashboard();
            }}
        }}, refreshSeconds * 1000);
    </script>
    </body></html>
    """
    return html


async def handle_dashboard_request(registry: Optional[WorkerRegistry] = None) -> HTMLResponse:
    if not CONFIG["dashboard"].get("enabled", True):
        raise HTTPException(status_code=404)
    reg = registry or REGISTRY
    refresh = CONFIG["dashboard"].get("refresh_seconds", 5)
    workers = reg.all_workers()
    total_queue = reg.total_queue_depth()
    total_in_flight = reg.total_in_flight()
    return HTMLResponse(render_dashboard_html(workers, total_queue, total_in_flight, refresh))
