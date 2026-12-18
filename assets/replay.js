// Browser-side corner replay player for corner_app.py.
// The server sends the pitch figure once plus compact per-frame arrays (replay-frames store);
// each tick only moves the points with Plotly.restyle, so playback runs at the tracking's 10 Hz.
window.cornerReplay = {
  control: function (tick, play, back, fwd, frames, value, disabled) {
    const nu = window.dash_clientside.no_update;
    const trig = (window.dash_clientside.callback_context.triggered[0] || {}).prop_id || "";
    if (!frames) return [0, true, "▶ Play"];
    const last = frames.n - 1;
    let v = (value === null || value === undefined) ? frames.start : value;
    if (trig.startsWith("replay-frames")) return [frames.start, true, "▶ Play"];
    if (trig.startsWith("btn-play")) {
      if (disabled) {                       // start playing (from the top if we are at the end)
        if (v >= last) v = 0;
        return [v, false, "❚❚ Pause"];
      }
      return [nu, true, "▶ Play"];
    }
    if (trig.startsWith("btn-back")) return [Math.max(0, v - 1), true, "▶ Play"];
    if (trig.startsWith("btn-fwd")) return [Math.min(last, v + 1), true, "▶ Play"];
    if (trig.startsWith("replay-tick")) {
      if (disabled) return [nu, nu, nu];
      if (v >= last) return [last, true, "↺ Replay"];
      return [v + 1, false, "❚❚ Pause"];
    }
    return [nu, nu, nu];
  },

  render: function (value, frames) {
    if (!frames || value === null || value === undefined) return null;
    const gd = document.querySelector("#replay .js-plotly-plot");
    if (!gd || !gd.data || gd.data.length < 6) return null;
    const i = Math.max(0, Math.min(frames.n - 1, value));
    const xs = frames.x.map(a => a[i]);
    const ys = frames.y.map(a => a[i]);
    window.Plotly.restyle(gd, { x: xs, y: ys }, [0, 1, 2, 3, 4]);
    window.Plotly.restyle(gd, { "marker.size": frames.ball_size[i] }, [3]);
    window.Plotly.restyle(gd, { text: [[frames.clock[i]]] }, [5]);
    return i;
  },
};
