"""
Interactive Plotly charts for the Streamlit dashboard.

Every function returns a plotly Figure (or None when there is nothing to plot).
Charts use fixed pixel heights that fit a laptop screen, stretch to the full
width, and inherit Streamlit's light/dark theme when shown with
st.plotly_chart(theme="streamlit"). The Flask UI keeps the matplotlib charts
in app.py.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Finviz-style diverging scale: red -> slate -> green
GAIN_SCALE = [[0.0, "#f63538"], [0.3, "#bf4045"], [0.45, "#8b444e"], [0.5, "#414554"],
              [0.55, "#35764e"], [0.7, "#2f9e4f"], [1.0, "#30cc5a"]]
UP, DOWN = "#22a35a", "#e5484d"
WINDOW_COLORS = ["#3b82f6", "#f59e0b", "#10b981", "#a855f7"]
FONT = "Source Sans, Source Sans Pro, Segoe UI, Roboto, sans-serif"


def _limit(values, pct=90, floor=0.5):
    """Colour-scale limit: ignore a few outliers so normal moves still show colour."""
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    return max(float(np.percentile(v, pct)) if len(v) else floor, floor)


def _hover_details(row):
    parts = []
    for base, last in (("Base Price", "Last Price"), ("Base Value", "Last Value")):
        if base in row and pd.notna(row.get(base)) and pd.notna(row.get(last)):
            parts.append(f"{row['Base Date']}: {row[base]:,.2f}<br>{row['Last Date']}: {row[last]:,.2f}")
    for col, label in (("Max Drawdown (%)", "Max drawdown"), ("Off High (%)", "Off range high"),
                       ("Volatility (%)", "Volatility")):
        if col in row and pd.notna(row.get(col)):
            parts.append(f"{label}: {row[col]:.2f}%")
    return "<br>".join(parts)


def _base_layout(fig, title, height):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=18)),
        height=height, margin=dict(l=10, r=10, t=56, b=10), font=dict(family=FONT),
        hoverlabel=dict(font=dict(family=FONT, size=13)))
    return fig


# --------------------------------------------------------------- market map
def _wrap(text, width=14):
    """Break a long tile label into lines of about `width` characters so it
    fits narrow tiles (e.g. 'India Manufacturing' -> 'India<br>Manufacturing')."""
    if len(text) <= width:
        return text
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "<br>".join(lines)


def market_map(df, title, group_col=None, value_col="Gain (%)", height=620):
    """Finviz-style treemap: one tile per row, coloured red -> green by gain,
    optionally grouped (e.g. by industry or category). Group tiles show the
    average gain of their members."""
    d = df.dropna(subset=[value_col]).reset_index(drop=True)
    if d.empty:
        return None
    lim = _limit(d[value_col])
    ids, labels, parents, values, colors, texts, hovers = [], [], [], [], [], [], []
    grouped = bool(group_col and group_col in d and d[group_col].notna().any())
    if grouped:
        d[group_col] = d[group_col].fillna("Other")
        for g, members in d.groupby(group_col, sort=False):
            avg = members[value_col].mean()
            ids.append(f"g::{g}"); labels.append(str(g)); parents.append("")
            values.append(len(members)); colors.append(float(np.clip(avg, -lim, lim)))
            texts.append(f"avg {avg:+.2f}%")
            hovers.append(f"{len(members)} members · average {avg:+.2f}%<br>"
                          f"best {members[value_col].max():+.2f}% · worst {members[value_col].min():+.2f}%")
    for _, r in d.iterrows():
        ids.append(f"l::{r['Name']}"); labels.append(_wrap(str(r["Name"])))
        parents.append(f"g::{r[group_col]}" if grouped else "")
        values.append(1); colors.append(float(np.clip(r[value_col], -lim, lim)))
        texts.append(f"{r[value_col]:+.2f}%")
        hovers.append(f"Gain {r[value_col]:+.2f}%<br>{_hover_details(r)}")

    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        text=texts, customdata=hovers,
        texttemplate="<b>%{label}</b><br>%{text}",
        hovertemplate="<b>%{label}</b><br>%{customdata}<extra></extra>",
        marker=dict(colors=colors, colorscale=GAIN_SCALE, cmin=-lim, cmid=0, cmax=lim,
                    line=dict(width=1.5, color="rgba(20,20,25,0.85)"),
                    colorbar=dict(title="Gain %", ticksuffix="%", thickness=12, len=0.75)),
        textfont=dict(color="white", family=FONT), insidetextfont=dict(color="white"),
        tiling=dict(pad=2), pathbar=dict(visible=grouped), maxdepth=3,
        sort=False,
    ))
    # No "hide" mode: Plotly then shrinks a label to fit its tile instead of
    # leaving the tile blank. Long names are wrapped so they stay readable.
    return _base_layout(fig, title, height)


# --------------------------------------------------------------- ranked bars
def ranked_bars(df, title, value_col="Gain (%)", height=540):
    """Bars sorted best -> worst, green/red, value on each bar, details on hover."""
    d = df.dropna(subset=[value_col]).reset_index(drop=True)
    if d.empty:
        return None
    g = d[value_col].astype(float)
    many = len(d) > 15
    fig = go.Figure(go.Bar(
        x=d["Name"], y=g, marker_color=[UP if v >= 0 else DOWN for v in g],
        marker_line_width=0, text=[f"{v:+.2f}%" for v in g],
        textposition="outside", textangle=-90 if many else 0, cliponaxis=False,
        textfont=dict(size=11 if many else 13),
        customdata=[_hover_details(r) for _, r in d.iterrows()],
        hovertemplate="<b>%{x}</b><br>Gain %{y:+.2f}%<br>%{customdata}<extra></extra>",
    ))
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinewidth=1.5,
                     range=_range(min(0, g.min()), max(0, g.max()), 0.28 if many else 0.15))
    fig.update_xaxes(tickangle=-90 if many else -30, tickfont=dict(size=11 if many else 15))
    fig.update_layout(bargap=0.18, showlegend=False)
    return _base_layout(fig, title, height)


# ------------------------------------------------------- 30/60/90-day windows
def window_bars(df, which="strongest", n=3, title_prefix="", height=520):
    """Grouped bars of each window's return for the n strongest/weakest rows
    (ranked by Sum of Ranks). Returns None if nothing is ranked."""
    ranked = df.dropna(subset=["Sum of Ranks"]) if "Sum of Ranks" in df else df.iloc[0:0]
    if ranked.empty:
        return None
    pick = ranked.head(n) if which == "strongest" else ranked.tail(n).iloc[::-1]
    ret_cols = [c for c in df.columns if c.endswith("D %") and not c.startswith("Off")]
    fig = go.Figure()
    for i, c in enumerate(ret_cols):
        vals = pick[c].astype(float)
        fig.add_bar(name=c.replace(" %", "ays").replace("D", " d", 1), x=pick["Name"], y=vals,
                    marker_color=WINDOW_COLORS[i % len(WINDOW_COLORS)],
                    text=[f"{v:+.2f}%" for v in vals], textposition="outside", cliponaxis=False,
                    textfont=dict(size=14),
                    hovertemplate="<b>%{x}</b><br>" + c.replace(" %", "") + ": %{y:+.2f}%<extra></extra>")
    allv = pick[ret_cols].to_numpy(float)
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinewidth=1.5,
                     range=_range(min(0, np.nanmin(allv)), max(0, np.nanmax(allv)), 0.15))
    fig.update_xaxes(tickfont=dict(size=17), tickprefix="<b>", ticksuffix="</b>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06,
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    title = f"{title_prefix}{which.title()} {len(pick)} by sum of 30/60/90-day ranks"
    return _base_layout(fig, title, height)


# ------------------------------------------------------------- seasonality
def seasonality_heatmap(heat, ticker, n_years, summary=None):
    """Year x month heatmap of monthly returns, with an 'Average' row."""
    z = heat.to_numpy(float) * 100
    years = [str(y) for y in heat.index]
    avg = np.nanmean(z, axis=0) if len(z) else np.full(12, np.nan)
    z = np.vstack([z, avg]) if len(z) else z
    years = years + ["Average"]
    lim = _limit(z, pct=95, floor=1.0)
    text = [[("" if not np.isfinite(v) else f"{v:+.1f}%") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=np.clip(z, -lim, lim), x=list(heat.columns), y=years, text=text,
        customdata=z, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=GAIN_SCALE, zmid=0, zmin=-lim, zmax=lim, xgap=2, ygap=2,
        hovertemplate="<b>%{x} %{y}</b>: %{customdata:+.2f}%<extra></extra>",
        colorbar=dict(title="Return", ticksuffix="%", thickness=12)))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(side="bottom", type="category")
    span = f"{heat.index.min()}" if heat.index.min() == heat.index.max() else f"{heat.index.min()}-{heat.index.max()}"
    return _base_layout(fig, f"Monthly seasonality of {ticker} ({span})", max(320, 34 * len(years) + 140))


# ---------------------------------------------------------------- candles
def candles(ticker, data, height=640):
    """Candlestick + volume with 20/50-day moving averages; no gaps for
    weekends/holidays (category axis)."""
    if data is None or data.empty:
        return None
    d = data.copy()
    x = d.index.strftime("%d %b %Y")
    has_vol = "Volume" in d and d["Volume"].fillna(0).sum() > 0
    fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True,
                        row_heights=[0.76, 0.24] if has_vol else [1.0], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=x, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name=ticker,
        increasing=dict(line=dict(color="#26a69a"), fillcolor="#26a69a"),
        decreasing=dict(line=dict(color="#ef5350"), fillcolor="#ef5350")), row=1, col=1)
    for win, color in ((20, "#f59e0b"), (50, "#3b82f6")):
        if len(d) >= win:
            fig.add_trace(go.Scatter(x=x, y=d["Close"].rolling(win).mean(), name=f"{win}-day avg",
                                     line=dict(color=color, width=1.6), hoverinfo="skip"), row=1, col=1)
    if has_vol:
        up = d["Close"] >= d["Open"]
        fig.add_trace(go.Bar(x=x, y=d["Volume"], name="Volume", showlegend=False,
                             marker_color=np.where(up, "rgba(38,166,154,0.55)", "rgba(239,83,80,0.55)"),
                             hovertemplate="Volume %{y:,.0f}<extra></extra>"), row=2, col=1)
    fig.update_xaxes(type="category", nticks=10, rangeslider_visible=False, showgrid=False)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_layout(hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    first, last = d.index[0], d.index[-1]
    chg = (d["Close"].iloc[-1] / d["Close"].iloc[0] - 1) * 100 if len(d) > 1 else 0.0
    return _base_layout(fig, f"{ticker}  ·  {first:%d %b %Y} – {last:%d %b %Y}  ·  {chg:+.2f}%", height)


# --------------------------------------------------------- EMA crossover signals
def ema_cross(df, trades, title, fast=3, slow=8, log_y=False, height=620):
    """Close with the fast/slow EMAs and the 40-bar EMA, BUY (green up) and
    SELL (red down) markers, sell warnings (orange x) and the time spent
    invested shaded green."""
    if df is None or df.empty:
        return None
    fig = go.Figure()
    for _, t in trades.iterrows():                         # invested stretches
        x1 = t["Sell signal"] if pd.notna(t["Sell signal"]) else df.index[-1]
        fig.add_vrect(x0=t["Buy signal"], x1=x1, fillcolor="rgba(46,160,67,0.10)",
                      line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                             line=dict(color="#8b949e", width=1.4)))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA fast"], name=f"{fast} EMA",
                             line=dict(color="#f59e0b", width=1.8)))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA slow"], name=f"{slow} EMA",
                             line=dict(color="#3b82f6", width=1.8)))
    if "EMA 40" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA 40"], name="40 EMA (trend)",
                                 line=dict(color="#a855f7", width=1.2, dash="dot"),
                                 visible="legendonly"))
    if len(trades):
        fig.add_trace(go.Scatter(
            x=trades["Buy signal"], y=trades["Buy price"], mode="markers", name="BUY",
            marker=dict(symbol="triangle-up", size=12, color="#16a34a",
                        line=dict(color="white", width=1)),
            hovertemplate="BUY %{x|%d %b %Y}<br>%{y:,.2f}<extra></extra>"))
        sells = trades.dropna(subset=["Sell signal"])
        fig.add_trace(go.Scatter(
            x=sells["Sell signal"], y=sells["Sell price"], mode="markers", name="SELL",
            marker=dict(symbol="triangle-down", size=12, color="#dc2626",
                        line=dict(color="white", width=1)),
            customdata=np.stack([sells["Gain (%)"], sells["Sell reason"]], axis=-1),
            hovertemplate="SELL %{x|%d %b %Y} (%{customdata[1]})<br>%{y:,.2f}"
                          "<br>trade %{customdata[0]:+.1f}%<extra></extra>"))
    if "Warning" in df and df["Warning"].any():
        w = df[df["Warning"]]
        fig.add_trace(go.Scatter(
            x=w.index, y=w["Close"] * 1.04, mode="markers", name="Sell warning",
            marker=dict(symbol="x", size=9, color="#f97316"),
            hovertemplate="Sell warning %{x|%d %b %Y}<extra></extra>"))
    if log_y:
        lo, hi = df["Close"].min(), df["Close"].max()
        # many decades: label only 1-2-5 steps; a narrow range: Plotly's own labels
        fig.update_yaxes(type="log", tickformat=",.0f",
                         dtick="D2" if lo > 0 and hi / lo > 30 else None)
    fig.update_yaxes(title_text="Price")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _base_layout(fig, title, height)


def equity_curves(curves, title, height=420):
    """Growth of 1 (log scale): following the signals vs buy and hold."""
    fig = go.Figure()
    for col, color in (("Signals", "#16a34a"), ("Buy & hold", "#8b949e")):
        fig.add_trace(go.Scatter(x=curves.index, y=curves[col], name=col,
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"{col}: %{{y:,.2f}}x<extra></extra>"))
    fig.update_yaxes(type="log", title_text="Growth of 1")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _base_layout(fig, title, height)


# ------------------------------------------------------------ annual returns
def annual_bars(df, title, avg=None, height=560):
    """Calendar-year returns: green/red bars with the % on each, the year-to-date
    bar drawn lighter, and an optional dashed average line."""
    if df is None or df.empty:
        return None
    r = df["Return (%)"].astype(float)
    ytd = df["Note"].str.startswith("Year to date")
    part = df["Note"].str.startswith("Part year")
    labels = [f"{y} YTD" if t else (f"{y}*" if p else str(y))
              for y, t, p in zip(df["Year"], ytd, part)]
    many = len(df) > 18
    fig = go.Figure(go.Bar(
        x=labels, y=r, marker_color=[UP if v >= 0 else DOWN for v in r],
        marker_opacity=[0.55 if t else 1 for t in ytd], marker_line_width=0,
        text=[] if len(df) > 35 else [f"{v:+.1f}%" if many else f"{v:+.2f}%" for v in r],
        textposition="outside", constraintext="none", textangle=-90 if many else 0,
        cliponaxis=False, textfont=dict(size=11 if many else 13),
        customdata=list(zip(df["Start"], df["End"], df["Note"])),
        hovertemplate=("<b>%{x}</b><br>Return %{y:+.2f}%<br>Start %{customdata[0]:,.2f}"
                       "<br>End %{customdata[1]:,.2f}<br>%{customdata[2]}<extra></extra>")))
    if avg is not None:
        fig.add_hline(y=avg, line=dict(color="#888", width=1.5, dash="dash"),
                      annotation_text=f"Average {avg:+.2f}%", annotation_position="top left",
                      annotation_font=dict(size=12, color="#888"))
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinewidth=1.5,
                     range=_range(min(0, r.min()), max(0, r.max()), 0.25 if many else 0.15))
    fig.update_xaxes(type="category", tickangle=-90 if many else -45,
                     tickfont=dict(size=11 if many else 13))
    fig.update_layout(bargap=0.2, showlegend=False)
    return _base_layout(fig, title, height)


# ------------------------------------------------ Stocks above 200 SMA (breadth)
def breadth_chart(daily, title, subtitle="", height=640):
    """Count (blue, left axis) and percentage (red, right axis) of stocks above
    their 200-day SMA, with HIGHEST / LOWEST / LATEST call-outs."""
    if daily is None or daily.empty:
        return None
    blue, red = "#1f77b4", "#d62728"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily["Count"], name="Number of companies",
                             line=dict(color=blue, width=3.5),
                             hovertemplate="%{x|%d %b %Y}: %{y:,} stocks<extra></extra>"))
    fig.add_trace(go.Scatter(x=daily.index, y=daily["Pct"], name="Percentage (%)", yaxis="y2",
                             line=dict(color=red, width=3.5),
                             hovertemplate="%{x|%d %b %Y}: %{y:.2f}%<extra></extra>"))
    fixed = daily["Total"].nunique() == 1
    pad = (daily["Count"].max() - daily["Count"].min()) * 0.08 or 1
    lo_c, hi_c = daily["Count"].min() - pad, daily["Count"].max() + pad
    if fixed:            # same scale on both axes, so the two lines sit on top of each other
        tot = daily["Total"].iloc[0]
        y2 = [lo_c / tot * 100, hi_c / tot * 100]
    else:
        ppad = (daily["Pct"].max() - daily["Pct"].min()) * 0.08 or 1
        y2 = [daily["Pct"].min() - ppad, daily["Pct"].max() + ppad]
    fig.update_layout(
        yaxis=dict(title=dict(text="Count", font=dict(color=blue)), range=[lo_c, hi_c],
                   tickfont=dict(color=blue), showgrid=True),
        yaxis2=dict(title=dict(text="Percentage (%)", font=dict(color=red)), range=y2,
                    overlaying="y", side="right", tickfont=dict(color=red), showgrid=False,
                    ticksuffix="%", tickformat=".0f"),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.12, x=0, xanchor="left"))
    fig.update_xaxes(showgrid=False, dtick="M1", tickformat="%b<br>%Y")
    hi_d, lo_d, last_d = daily["Pct"].idxmax(), daily["Pct"].idxmin(), daily.index[-1]
    span = (daily.index[-1] - daily.index[0]) or pd.Timedelta(days=1)
    side = lambda d: -110 if (d - daily.index[0]) / span > 0.55 else 110   # point boxes inwards
    spots = [(hi_d, "HIGHEST", "#2ca02c", "#d9f7d9", side(hi_d), 45),
             (lo_d, "LOWEST", red, "#fde2e2", side(lo_d), -45),
             (last_d, "LATEST", "#ff7f0e", "#fff4d6", -80, -75)]
    seen = set()
    for d, label, col, bg, ax, ay in spots:
        if d in seen and label == "LATEST":
            ay = 70                                  # latest is also the high/low: move the box
        seen.add(d)
        pct = daily.loc[d, "Pct"]
        fig.add_trace(go.Scatter(x=[d], y=[pct], yaxis="y2", mode="markers", showlegend=False,
                                 hoverinfo="skip", marker=dict(size=12, color=col,
                                                               line=dict(color="white", width=1.5))))
        fig.add_annotation(x=d, y=pct, yref="y2", ax=ax, ay=ay, showarrow=True, arrowhead=2,
                           arrowwidth=2.5, arrowcolor=col, bgcolor=bg, bordercolor="#333",
                           borderwidth=1, borderpad=6,
                           font=dict(size=13, color="#222"),
                           text=f"<b>{label}</b><br><b>{pct:.2f}%</b><br>{d:%d %b %Y}")
    full = f"{title}<br><sup>{subtitle}</sup>" if subtitle else title
    return _base_layout(fig, full, height)


def breadth_by_group(long_df, col, title, height=460):
    """Daily count of stocks above the 200 SMA per group (e.g. market cap)."""
    if long_df is None or long_df.empty:
        return None
    t = long_df.groupby(["Date", col])["Symbol"].nunique().unstack(col).fillna(0)
    order = t.iloc[-1].sort_values(ascending=False).index
    palette = ["#2563eb", "#16a34a", "#f59e0b", "#a855f7", "#ef4444", "#6b7280"]
    fig = go.Figure()
    for i, g in enumerate(order[:6]):
        fig.add_trace(go.Scatter(x=t.index, y=t[g], name=str(g),
                                 line=dict(width=2.5, color=palette[i % len(palette)]),
                                 hovertemplate=f"{g}: %{{y:,}}<extra></extra>"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title_text="Stocks above 200 SMA")
    fig.update_layout(hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _base_layout(fig, title, height)


def apply_ink(fig, ink):
    """Make chart text solid black (light theme) or white (dark theme): titles,
    axis labels, legend, colour-bar labels and the value labels above bars.
    Text drawn on coloured tiles (market map, heatmap) stays white."""
    fig.update_layout(font_color=ink, title_font_color=ink, legend_font_color=ink)
    fig.update_xaxes(tickfont_color=ink, title_font_color=ink)
    fig.update_yaxes(tickfont_color=ink, title_font_color=ink)
    for tr in fig.data:
        if tr.type == "bar" and tr.text is not None:
            tr.textfont.color = ink
        if tr.type == "treemap":
            tr.marker.colorbar.tickfont.color = ink
            tr.marker.colorbar.title.font.color = ink
            tr.pathbar.textfont.color = ink
        if tr.type == "heatmap":
            tr.colorbar.tickfont.color = ink
            tr.colorbar.title.font.color = ink
    return fig


def _range(lo, hi, pad):
    """Y-axis range with room for value labels; only extends below 0 when a
    value is negative (so labels sit close to the bars)."""
    span = max(abs(lo), abs(hi)) or 1.0
    return [lo - span * pad if lo < 0 else 0, hi + span * pad if hi > 0 else 0]


# --------------------------------------------------------------- social posts
SOCIAL_SIZES = {          # name -> (width, height) of the final image in pixels
    "Instagram square (1080×1080)": (1080, 1080),
    "Instagram portrait (1080×1350)": (1080, 1350),
    "Instagram story (1080×1920)": (1080, 1920),
}


def _sideways_bars(fig, h, max_rows=None):
    """A long single-series column chart (e.g. 50 stocks) turned into
    horizontal bars, best at the top, so each name gets a readable row on a
    phone-shaped image. If there are more rows than fit, the middle is
    dropped and the top and bottom performers are kept. Returns
    (figure, note) where note says what was left out."""
    tr = fig.data[0]
    names, vals = list(tr.x), [float(v) for v in tr.y]
    colors = list(tr.marker.color) if tr.marker.color is not None else None
    hov = list(tr.customdata) if tr.customdata is not None else [""] * len(names)
    fit = max_rows or max(10, int((h - 150) / 15))   # rows that stay readable
    idx, note = list(range(len(names))), ""
    if len(names) > fit:
        k = fit // 2
        idx = idx[:k] + idx[-k:]
        note = f"Top {k} and bottom {k} of {len(names)}"
    rows = len(idx)
    fs = int(min(13, max(7 if max_rows else 9, (h - 150) / rows * 0.62)))
    new = go.Figure(go.Bar(
        y=[names[i] for i in idx], x=[vals[i] for i in idx], orientation="h",
        marker_color=[colors[i] for i in idx] if colors else None, marker_line_width=0,
        text=[f"{vals[i]:+.2f}%" for i in idx], textposition="outside", cliponaxis=False,
        textfont=dict(size=fs), customdata=[hov[i] for i in idx],
        hovertemplate="<b>%{y}</b><br>Gain %{x:+.2f}%<br>%{customdata}<extra></extra>"))
    lo, hi = min(0, min(vals)), max(0, max(vals))
    span = (hi - lo) or 1
    # room for the value labels outside both ends, so "-3.15%" never touches the names
    new.update_xaxes(ticksuffix="%", zeroline=True, zerolinewidth=1.5,
                     range=[lo - (0.28 * span if lo < 0 else 0), hi + (0.22 * span if hi > 0 else 0)])
    new.update_yaxes(autorange="reversed", type="category", tickfont=dict(size=fs))
    new.update_layout(title=fig.layout.title, font=fig.layout.font, bargap=0.2, showlegend=False)
    return new, note


def social_layout(fig, width, height, footer=None, scale=2, sideways_min=13, max_rows=None):
    """Re-lay a chart out for a fixed-size image post: drawn at width/scale x
    height/scale screen pixels (saved at `scale`x, so text stays readable),
    white background, black text, the dates and `footer` (e.g. the website)
    on a second title line, colour bar along the bottom. Long column charts
    (at least `sideways_min` bars) become horizontal bars. Returns the figure
    to show (may be a new one)."""
    w, h = width // scale, height // scale
    note = ""
    bars = [t for t in fig.data if t.type == "bar"]
    if (len(fig.data) == 1 and bars and (bars[0].orientation or "v") == "v"
            and len(bars[0].x) >= sideways_min):
        fig, note = _sideways_bars(fig, h, max_rows)
    title = fig.layout.title.text or ""
    head, tail = (title.split(": ", 1) if ": " in title and "<br>" not in title
                  else (title, ""))
    sub = "  ·  ".join(x for x in (tail, note, footer) if x)
    title = f"<b>{head}</b>" + (f"<br><span style='font-size:13px'>{sub}</span>" if sub else "")
    fig.update_layout(
        width=w, height=h, autosize=False,
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=17)),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=12, r=16, t=88, b=14),
        # Legend just under the title, so it never collides with x-axis labels.
        legend=dict(orientation="h", y=1.0, x=0.5, xanchor="center", yanchor="bottom",
                    font=dict(size=12)))
    named = [t for t in fig.data if t.name and t.showlegend is not False]
    if len(named) > 1 and fig.layout.showlegend is not False:
        fig.update_layout(margin_t=112)
    else:
        fig.update_layout(showlegend=False)      # one entry adds nothing
    # Grouped bars with long category names: wrap the names so neighbours
    # don't run into each other on the narrow image.
    if len(bars) > 1 and all((t.orientation or "v") == "v" for t in bars):
        for t in fig.data:
            if t.type == "bar" and t.x is not None:
                t.x = [_wrap(str(v), 12) for v in t.x]
    fig.update_xaxes(automargin=True, gridcolor="#e5e5e5", zerolinecolor="#bbbbbb")
    fig.update_yaxes(automargin=True, gridcolor="#e5e5e5", zerolinecolor="#bbbbbb")
    apply_ink(fig, "#000000")
    for tr in fig.data:
        bar = (tr.marker.colorbar if tr.type == "treemap" else
               tr.colorbar if tr.type == "heatmap" else None)
        if bar is not None:
            below = 0.0 if tr.type == "treemap" else 0.09   # heatmap: under the month names
            bar.update(orientation="h", y=-below, yanchor="top", x=0.5, xanchor="center",
                       len=0.6, thickness=10, title=dict(side="top"))
            fig.update_layout(margin_b=60 if tr.type == "treemap" else 90)
    return fig
