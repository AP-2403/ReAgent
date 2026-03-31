"""
app.py - Day 9 COMPLETE
Streamlit UI with live agent trace and report viewer.
Run with: streamlit run app.py
"""

import streamlit as st
import threading
import queue
import time
import os
import sys

# Page config
st.set_page_config(
    page_title="DeepDossier",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .agent-card {
        padding: 10px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        border-left: 4px solid #ccc;
        background: #f9f9f9;
    }
    .agent-running {
        border-left-color: #f0a500;
        background: #fffbf0;
    }
    .agent-done {
        border-left-color: #22c55e;
        background: #f0fdf4;
    }
    .agent-rerun {
        border-left-color: #ef4444;
        background: #fff5f5;
    }
    .agent-waiting {
        border-left-color: #d1d5db;
        background: #f9fafb;
        color: #9ca3af;
    }
    .score-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 8px;
    }
    .score-good  { background: #dcfce7; color: #166534; }
    .score-ok    { background: #fef9c3; color: #854d0e; }
    .score-bad   { background: #fee2e2; color: #991b1b; }
    .loop-badge  {
        background: #ede9fe;
        color: #5b21b6;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .stTextArea textarea { font-family: monospace; }
    div[data-testid="stMarkdownContainer"] h1 { font-size: 1.5rem; }
    div[data-testid="stMarkdownContainer"] h2 { font-size: 1.2rem; }
</style>
""", unsafe_allow_html=True)

# ── Agent definitions ─────────────────────────────────────────────────────────
AGENTS = [
    {"key": "orchestrator", "label": "Orchestrator",   "icon": "O", "color": "#7c3aed"},
    {"key": "scout",        "label": "Scout",          "icon": "S", "color": "#16a34a"},
    {"key": "expert",       "label": "Domain Expert",  "icon": "E", "color": "#0891b2"},
    {"key": "analyst",      "label": "Analyst",        "icon": "A", "color": "#2563eb"},
    {"key": "contrarian",   "label": "Contrarian",     "icon": "C", "color": "#dc2626"},
    {"key": "citation",     "label": "Citation",       "icon": "V", "color": "#d97706"},
    {"key": "critic",       "label": "Critic",         "icon": "R", "color": "#7c3aed"},
    {"key": "synthesizer",  "label": "Synthesizer",    "icon": "M", "color": "#0891b2"},
    {"key": "reporter",     "label": "Reporter",       "icon": "P", "color": "#374151"},
]

# ── Session state init ────────────────────────────────────────────────────────
if "running"       not in st.session_state: st.session_state.running       = False
if "done"          not in st.session_state: st.session_state.done          = False
if "logs"          not in st.session_state: st.session_state.logs          = []
if "agent_status"  not in st.session_state: st.session_state.agent_status  = {}
if "agent_scores"  not in st.session_state: st.session_state.agent_scores  = {}
if "report"        not in st.session_state: st.session_state.report        = ""
if "loop_count"    not in st.session_state: st.session_state.loop_count    = 0
if "final_state"   not in st.session_state: st.session_state.final_state   = None
if "log_queue"     not in st.session_state: st.session_state.log_queue     = queue.Queue()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">DeepDossier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Multi-agent research system · '
    'MSA memory · Reflexion critic · MoA synthesis · STORM report</div>',
    unsafe_allow_html=True,
)

# ── Query input ───────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "Research query",
        placeholder="e.g. OpenAI competitive landscape 2026",
        label_visibility="collapsed",
        disabled=st.session_state.running,
    )
with col_btn:
    run_btn = st.button(
        "Research",
        type="primary",
        disabled=st.session_state.running or not query,
        use_container_width=True,
    )

# ── Main layout ───────────────────────────────────────────────────────────────
col_trace, col_report = st.columns([1, 2])

# ── Agent trace panel ─────────────────────────────────────────────────────────
with col_trace:
    st.markdown("#### Agent trace")

    if st.session_state.loop_count > 0:
        st.markdown(
            f'<span class="loop-badge">Reflexion loops: {st.session_state.loop_count}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

    trace_placeholder = st.empty()

    def render_trace():
        html = ""
        for agent in AGENTS:
            key    = agent["key"]
            label  = agent["label"]
            status = st.session_state.agent_status.get(key, "waiting")
            score  = st.session_state.agent_scores.get(key)

            if status == "running":
                card_cls = "agent-card agent-running"
                icon_html = f'<span style="color:{agent["color"]};font-weight:700;">{agent["icon"]}</span>'
                status_text = "running..."
            elif status == "rerun":
                card_cls = "agent-card agent-rerun"
                icon_html = f'<span style="color:#dc2626;font-weight:700;">{agent["icon"]}</span>'
                status_text = "re-running"
            elif status == "done":
                card_cls = "agent-card agent-done"
                icon_html = f'<span style="color:#16a34a;font-weight:700;">{agent["icon"]}</span>'
                status_text = "done"
            else:
                card_cls = "agent-card agent-waiting"
                icon_html = f'<span style="color:#9ca3af;">{agent["icon"]}</span>'
                status_text = "waiting"

            score_html = ""
            if score is not None and status == "done":
                s = float(score)
                cls = "score-good" if s >= 7 else ("score-ok" if s >= 5 else "score-bad")
                score_html = f'<span class="score-pill {cls}">{s:.1f}/10</span>'

            html += f"""
            <div class="{card_cls}">
                {icon_html} <strong>{label}</strong>{score_html}
                <span style="float:right;font-size:0.75rem;color:#6b7280;">{status_text}</span>
            </div>"""
        return html

    trace_placeholder.markdown(render_trace(), unsafe_allow_html=True)

    # Log output
    st.markdown("#### Log")
    log_placeholder = st.empty()

    def render_logs():
        logs = st.session_state.logs[-30:]  # last 30 lines
        log_placeholder.code("\n".join(logs), language=None)

    render_logs()

# ── Report panel ──────────────────────────────────────────────────────────────
with col_report:
    st.markdown("#### Report")
    report_placeholder = st.empty()

    if st.session_state.report:
        report_placeholder.markdown(st.session_state.report)
    elif st.session_state.running:
        report_placeholder.info("Research in progress — report will appear here when complete...")
    else:
        report_placeholder.info("Enter a query and click Research to begin.")

    if st.session_state.report:
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "Download Markdown",
                data=st.session_state.report,
                file_name=f"deepdossier_{query[:30].replace(' ','_') if query else 'report'}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl_col2:
            if st.session_state.final_state:
                sources = list(dict.fromkeys(
                    url
                    for f in st.session_state.final_state.get("findings", {}).values()
                    for url in f.get("sources", [])
                    if url
                ))
                sources_text = "\n".join(f"- {s}" for s in sources)
                st.download_button(
                    "Download Sources",
                    data=sources_text,
                    file_name="sources.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

# ── Run pipeline in background thread ────────────────────────────────────────
def run_pipeline(query_text: str, log_q: queue.Queue):
    """Runs the full agent pipeline and pushes status updates to the queue."""

    def push(msg_type: str, **kwargs):
        log_q.put({"type": msg_type, **kwargs})

    try:
        push("log", text=f"Starting pipeline: {query_text}")

        from graph import compile_graph
        app = compile_graph()
        push("log", text="Graph compiled")

        initial = {
            "query":            query_text,
            "sub_questions":    [],
            "agent_questions":  {},
            "memory_chunks":    [],
            "findings":         {},
            "confidence_scores":{},
            "critiques":        {},
            "agents_to_rerun":  [],
            "iteration_count":  0,
            "synthesis":        "",
            "report":           "",
            "report_sections":  {},
            "status":           "starting",
            "errors":           [],
        }

        # Stream events from LangGraph
        for event in app.stream(initial, stream_mode="updates"):
            for node_name, node_output in event.items():

                push("agent_status", agent=node_name, status="done")
                push("log", text=f"[{node_name}] complete")

                # Extract scores if critic ran
                if node_name == "critic":
                    scores  = node_output.get("confidence_scores", {})
                    rerun   = node_output.get("agents_to_rerun", [])
                    loops   = node_output.get("iteration_count", 0)
                    for a, s in scores.items():
                        push("score", agent=a, score=s)
                    for a in rerun:
                        push("agent_status", agent=a, status="rerun")
                        push("log", text=f"[critic] {a} flagged for re-run (score: {scores.get(a,0):.1f})")
                    push("loops", count=loops)

                # Mark next agents as running
                running_map = {
                    "orchestrator": ["scout"],
                    "scout":        ["expert", "analyst", "contrarian", "citation"],
                    "expert":       ["analyst"],
                    "analyst":      ["contrarian"],
                    "contrarian":   ["citation"],
                    "citation":     ["critic"],
                    "critic":       ["synthesizer"],
                    "synthesizer":  ["reporter"],
                }
                for next_agent in running_map.get(node_name, []):
                    push("agent_status", agent=next_agent, status="running")

        push("log", text="Pipeline complete")
        push("done", state=initial)

    except Exception as e:
        push("log",   text=f"ERROR: {e}")
        push("error", text=str(e))


if run_btn and query:
    # Reset state
    st.session_state.running      = True
    st.session_state.done         = False
    st.session_state.logs         = []
    st.session_state.agent_status = {a["key"]: "waiting" for a in AGENTS}
    st.session_state.agent_scores = {}
    st.session_state.report       = ""
    st.session_state.loop_count   = 0
    st.session_state.final_state  = None
    st.session_state.log_queue    = queue.Queue()
    st.session_state.agent_status["orchestrator"] = "running"

    # Start background thread
    t = threading.Thread(
        target=run_pipeline,
        args=(query, st.session_state.log_queue),
        daemon=True,
    )
    t.start()
    st.session_state._thread = t
    st.rerun()

# ── Poll queue and update UI while running ────────────────────────────────────
if st.session_state.running:
    log_q = st.session_state.log_queue

    # Drain the queue
    updated = False
    while not log_q.empty():
        msg = log_q.get_nowait()
        updated = True

        if msg["type"] == "log":
            st.session_state.logs.append(msg["text"])

        elif msg["type"] == "agent_status":
            st.session_state.agent_status[msg["agent"]] = msg["status"]

        elif msg["type"] == "score":
            st.session_state.agent_scores[msg["agent"]] = msg["score"]

        elif msg["type"] == "loops":
            st.session_state.loop_count = msg["count"]

        elif msg["type"] == "done":
            st.session_state.running = False
            st.session_state.done    = True
            # Get final state from output file
            try:
                output_dir = "./output"
                files = sorted(
                    [f for f in os.listdir(output_dir) if f.endswith(".md")],
                    key=lambda f: os.path.getmtime(os.path.join(output_dir, f)),
                    reverse=True,
                )
                if files:
                    with open(os.path.join(output_dir, files[0]), encoding="utf-8") as f:
                        st.session_state.report = f.read()
            except Exception:
                pass

        elif msg["type"] == "error":
            st.session_state.running = False
            st.error(f"Pipeline error: {msg['text']}")

    # Re-render trace and logs
    trace_placeholder.markdown(render_trace(), unsafe_allow_html=True)
    render_logs()

    if st.session_state.report:
        report_placeholder.markdown(st.session_state.report)

    # Keep polling every second while running
    if st.session_state.running:
        time.sleep(1)
        st.rerun()
    else:
        st.rerun()
