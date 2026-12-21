"""
Viewer: decay modes of the highlighted line zoomed to (Zoom / ◀ / ▶).

The table (core/decay_modes.py) lists every decay channel of that ion with its
daughter ion; Go zooms to the daughter's line at the same harmonic (same
±zoom window) and marks it on the plot.  The table then shows the daughter's
own decays, with a Back button to the line first zoomed to.  A daughter
outside the spectrum at that harmonic: a message, and buttons for the other
harmonics of the settings where it is inside the spectrum.

Part of Theia (theia/theia.py); imported by viewer.py.
"""

import time

import dash
from dash import dcc, html, Input, Output, State, ALL

from core import decay_modes

from .app import app
from .common import ACCENT, HELP_STYLE

# stores: v-decay-nav  {"src", "root": {ion, h, f}, "cur": {ion, h, f}, "chain": [ion, ...]}
#         v-decay-rows [{daughter, f: {h: Hz}}] for the table shown (Go buttons look up here)
#         v-sim-ctx    placing of lines in the spectrum shown (set by v_update_figure)

_TH = {"background": ACCENT, "color": "white", "fontWeight": "600", "fontSize": "11px",
       "padding": "3px 5px", "textAlign": "left", "whiteSpace": "nowrap"}
_TD = {"fontSize": "12px", "padding": "3px 5px", "borderBottom": "1px solid #dddddd",
       "verticalAlign": "middle"}
_BTN = {"backgroundColor": ACCENT, "color": "white", "padding": "0 7px", "fontSize": "12px",
        "lineHeight": "18px"}


def decay_box():
    """Sidebar block (under Highlight Ions)."""
    return html.Div([
        html.Button(id="v-decay-back", className="btn btn-outline-secondary btn-sm",
                    style={"display": "none"}, title="Zoom back to the line you started from"),
        html.Div(id="v-decay-box", children=_hint()),
        html.Div(id="v-decay-msg", style={"fontSize": "12px", "marginTop": "6px"}),
        dcc.Store(id="v-decay-nav", data=None),
        dcc.Store(id="v-decay-rows", data=[]),
        dcc.Store(id="v-sim-ctx", data=None),
        html.Div(id="_v-decay-mark-hook", style={"display": "none"}),
    ], style={"width": "100%", "marginBottom": "10px"})


def _hint(text="Zoom to a highlighted line to see its decay modes"):
    return html.Span(text, style={"color": "#888", "fontSize": "12px"})


def _same(a, b):
    return bool(a and b and a.get("ion") == b.get("ion") and int(a.get("h")) == int(b.get("h")))


def _active_nav(nav, zoomed, ctx):
    """The navigation state if it still belongs to the zoomed line and spectrum."""
    if not nav or not zoomed or not ctx:
        return None
    if nav.get("src") != ctx.get("src") or not _same(nav.get("root"), zoomed):
        return None
    return nav


def _freqs(names, ctx):
    if not names or not ctx:
        return {}
    return decay_modes.frequencies(
        names, ctx["ref_name"], {int(h): v for h, v in ctx["ref_rev_by_h"].items()},
        ctx["gamma_t"], ctx["harmonics"], ctx["correction_enabled"], ctx["corr"],
        {int(h): v for h, v in (ctx.get("corr_by_h") or {}).items()})


@app.callback(
    Output("v-decay-box", "children"),
    Output("v-decay-rows", "data"),
    Output("v-decay-back", "children"),
    Output("v-decay-back", "style"),
    Input("v-zoom-idx", "data"),
    Input("v-decay-nav", "data"),
    Input("v-sim-ctx", "data"),
)
def v_decay_table(zoomed, nav, ctx):
    box, data, back = _decay_table(zoomed, nav, ctx)
    style = {"display": "none"}
    if back:
        style = {"fontSize": "12px", "padding": "0 8px", "marginBottom": "4px"}
    return box, data, f"◀ Back to {back}" if back else "", style


def _decay_table(zoomed, nav, ctx):
    """(table, row data, root ion for the Back button or None)."""
    if not zoomed:
        return _hint(), [], None
    if not ctx:
        return _hint("No spectrum drawn"), [], None
    nav = _active_nav(nav, zoomed, ctx)
    cur = nav["cur"] if nav else zoomed
    ion, h = cur["ion"], int(cur["h"])
    try:
        t = decay_modes.decay_table(ion)
    except Exception as exc:
        return _hint(f"{ion}: {exc}"), [], None
    names = [r["daughter"] for r in t["rows"] if r["daughter"]]
    try:
        fr = _freqs(names, ctx)
    except Exception as exc:
        fr = {}
        t["notes"].append(f"daughter frequencies not calculated: {exc}")
    lo, hi = ctx["fmin"], ctx["fmax"]

    head = [html.Div([
        html.Span(ion, style={"fontWeight": "700"}),
        html.Span(f"  h{h}", style={"color": "#555"}),
        html.Span(f"  T½ {t['t_half']}" + (" (atom)" if t.get("t_half_ion") else "")
                  if t["t_half"] else "", style={"color": "#888", "fontSize": "12px"}),
        html.Span(f"  ·  ≈ {t['t_half_ion']} (this ion)" if t.get("t_half_ion") else "",
                  title=t.get("t_half_ion_note") or "",
                  style={"color": "#555", "fontSize": "12px", "fontWeight": "600"}),
    ] + [html.Span(f"  ·  ≈ {x['text']} (hyperfine {x['label']})",
                   title="hyperfine: H-like ion in a single hyperfine state (see the notes)",
                   style={"color": "#555", "fontSize": "12px"})
         for x in t.get("t_half_ion_hf") or []],
        style={"fontSize": "13px", "marginBottom": "2px"})]
    back = None
    if nav and not _same(nav["cur"], nav["root"]):
        back = nav["root"]["ion"]
        head.append(html.Div("Path: " + " → ".join(nav.get("chain") or []),
                             style={"fontSize": "11px", "color": "#888", "marginBottom": "4px"}))

    rows, data = [], []
    for i, r in enumerate(t["rows"]):
        tip = [f"{r['mode_name']}: {r['mode_pct']} of decays (NUBASE2020)"]
        tip += [x for x in (r["split_text"], r["feed_text"], r["note"]) if x]
        if r["daughter_ex"]:
            tip.append(f"daughter E_x = {r['daughter_ex']:g} keV")
        f_d = fr.get(r["daughter"], {}) if r["daughter"] else {}
        if r["daughter"] and h in f_d:
            f = f_d[h]
            inside = lo <= f <= hi
            tip.append(f"f_sim (h{h}) = {f:,.1f} Hz" + ("" if inside else "  (outside this spectrum)"))
        tip.append(f"source: {r['source']}")
        if r["daughter"]:
            go = html.Button("Go", id={"type": "v-decay-go", "i": i}, className="btn btn-sm",
                             style=_BTN, title=f"Zoom to {r['daughter']} at h{h}")
            dcell = r["daughter"]
        else:
            go = ""
            dcell = html.Span(r["reason"] or "–", style={"color": "#999", "fontSize": "11px"})
        rows.append(html.Tr([
            html.Td(r["channel"], style=_TD),
            html.Td(dcell, style={**_TD, "whiteSpace": "nowrap" if r["daughter"] else "normal"}),
            html.Td(r["prob_text"], style={**_TD, "whiteSpace": "nowrap"}),
            html.Td(go, style=_TD),
        ], title="\n".join(tip)))
        data.append({"daughter": r["daughter"], "f": {str(k): v for k, v in f_d.items()}})
    if not rows:
        table = _hint("No decay channels")
    else:
        table = html.Table([
            html.Thead(html.Tr([html.Th(x, style=_TH) for x in ("Decay", "Daughter", "Branch", "")])),
            html.Tbody(rows)], style={"borderCollapse": "collapse", "width": "100%"})
    foot = [html.Small(n, style=HELP_STYLE) for n in t["notes"]]
    foot.append(html.Small(t["data_status"] + ". Hover a row for details.", style=HELP_STYLE))
    return html.Div(head + [table] + foot), data, back


@app.callback(
    Output("v-decay-nav", "data"),
    Output("v-zoom", "data", allow_duplicate=True),
    Output("v-decay-msg", "children"),
    Input({"type": "v-decay-go", "i": ALL}, "n_clicks"),
    Input({"type": "v-decay-alt", "i": ALL, "h": ALL}, "n_clicks"),
    Input("v-decay-back", "n_clicks"),
    Input("v-zoom-btn", "n_clicks"),
    Input("v-zoom-prev", "n_clicks"),
    Input("v-zoom-next", "n_clicks"),
    Input("v-zoom-full", "n_clicks"),
    State("v-decay-rows", "data"),
    State("v-decay-nav", "data"),
    State("v-zoom-idx", "data"),
    State("v-sim-ctx", "data"),
    State("v-zoom-width", "value"),
    prevent_initial_call=True,
)
def v_decay_go(_go, _alt, _back, _z, _p, _n, _f, rows, nav, zoomed, ctx, width):
    nu = dash.no_update
    trig = dash.callback_context.triggered_id
    val = dash.callback_context.triggered[0]["value"] if dash.callback_context.triggered else None
    if isinstance(trig, str) and trig.startswith("v-zoom-"):
        return None, nu, ""                       # the user picked another line: start again
    if not val or not zoomed or not ctx:
        return nu, nu, nu                         # buttons (re)created, not clicked
    from .viewer import _v_zoom_hw
    hw = _v_zoom_hw(width)
    nav = _active_nav(nav, zoomed, ctx) or {
        "src": ctx["src"], "root": {k: zoomed[k] for k in ("ion", "h", "f")},
        "cur": {k: zoomed[k] for k in ("ion", "h", "f")}, "chain": [zoomed["ion"]]}

    def zoom(f):
        return {"x": [f - hw, f + hw], "reapply": False, "t": time.time()}

    if trig == "v-decay-back":
        root = nav["root"]
        return {**nav, "cur": root, "chain": [root["ion"]]}, zoom(root["f"]), ""
    i = trig.get("i") if isinstance(trig, dict) else None
    if i is None or i >= len(rows or []) or not rows[i].get("daughter"):
        return nu, nu, nu
    d = rows[i]["daughter"]
    h = int(trig["h"]) if trig.get("type") == "v-decay-alt" else int(nav["cur"]["h"])
    f_by_h = {int(k): v for k, v in (rows[i].get("f") or {}).items()}
    lo, hi = ctx["fmin"], ctx["fmax"]
    f = f_by_h.get(h)
    if f is not None and lo <= f <= hi:
        chain = (nav.get("chain") or [nav["root"]["ion"]]) + [d]
        return {**nav, "cur": {"ion": d, "h": h, "f": f}, "chain": chain}, zoom(f), ""
    # outside the spectrum at this harmonic: offer the others
    others = sorted(k for k, v in f_by_h.items() if k != h and lo <= v <= hi)
    where = f"at {f:,.0f} Hz" if f is not None else "not placed"
    msg = [html.Div(f"{d} h{h} is {where}, outside this spectrum "
                    f"({lo:,.0f} – {hi:,.0f} Hz).", style={"color": "#c0392b"})]
    if others:
        msg.append(html.Div([html.Span("View it at another harmonic: ", style={"color": "#555"})] + [
            html.Button(f"h{k}", id={"type": "v-decay-alt", "i": i, "h": k},
                        className="btn btn-outline-secondary btn-sm",
                        style={"fontSize": "12px", "padding": "0 6px", "marginRight": "4px"})
            for k in others], style={"marginTop": "4px"}))
    else:
        msg.append(html.Div("It is not inside this spectrum at any harmonic of the settings.",
                            style={"color": "#555"}))
    return nu, nu, msg


# Marker on the daughter's line: a dotted orange line with its name, kept
# through redraws (re-added after each plot if missing).
app.clientside_callback(
    """
    function(nav, zoomed, fig) {
        var want = null;
        if (nav && zoomed && nav.cur && nav.root &&
            nav.root.ion === zoomed.ion && +nav.root.h === +zoomed.h &&
            !(nav.cur.ion === nav.root.ion && +nav.cur.h === +nav.root.h)) {
            want = {f: nav.cur.f, text: nav.cur.ion + ', h' + nav.cur.h + ' (decay daughter)'};
        }
        window._vDecayMark = want;
        function apply() {
            var gd = document.querySelector('#viewer-graph .js-plotly-plot');
            if (!gd || !gd.layout) return;
            var w = window._vDecayMark;
            var shapes = (gd.layout.shapes || []).filter(function(s) { return s.name !== 'decay-mark'; });
            var had = (gd.layout.shapes || []).filter(function(s) { return s.name === 'decay-mark'; })[0];
            if (w && had && had.x0 === w.f && had.label && had.label.text === w.text) return;
            if (!w && !had) return;
            if (w) {
                shapes.push({type: 'line', name: 'decay-mark', xref: 'x', yref: 'paper',
                             x0: w.f, x1: w.f, y0: 0, y1: 1, layer: 'above',
                             line: {color: '#f57d15', width: 3, dash: 'dot'},
                             label: {text: w.text, textposition: 'end', textangle: 0,
                                     xanchor: 'left', yanchor: 'top', padding: 6,
                                     font: {color: '#f57d15', size: 13}}});
            }
            Plotly.relayout(gd, {shapes: shapes});
        }
        var gd = document.querySelector('#viewer-graph .js-plotly-plot');
        if (gd && typeof gd.on === 'function' && !gd._decayMarkHook) {
            gd._decayMarkHook = true;
            gd.on('plotly_afterplot', function() { setTimeout(apply, 0); });
        }
        setTimeout(apply, 0);
        setTimeout(apply, 300);
        return '';
    }
    """,
    Output("_v-decay-mark-hook", "children"),
    Input("v-decay-nav", "data"),
    Input("v-zoom-idx", "data"),
    Input("viewer-graph", "figure"),
)
