import sys
from pathlib import Path
from datetime import datetime

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="JalDrishti AI — Uttar Pradesh Water Intelligence",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Immediate boot surface — rendered before heavy data/model imports.
# Prevents the app from feeling like a dead black screen during reruns/startup.
# -----------------------------------------------------------------------------
BOOT_CSS = """
<style>
:root{--bg:#000;--panel:#08090b;--panel2:#0c0e11;--border:#20242a;--text:#f7f8fa;--muted:#88919d;--accent:#8aa9cc;--good:#9bbda7;--warn:#c4ae84;--bad:#c99393}
html,body,[class*="css"]{font-family:Inter,"Segoe UI",Aptos,system-ui,-apple-system,sans-serif}
.stApp,[data-testid="stAppViewContainer"]{background:#000;color:var(--text)}
[data-testid="stHeader"]{background:rgba(0,0,0,0)}
.block-container{padding-top:1.25rem;padding-bottom:3rem;max-width:1540px}
.boot-wrap{height:72vh;display:flex;align-items:center;justify-content:center;background:#000}
.boot-card{width:min(760px,92vw);border:1px solid #1c2026;border-radius:18px;background:#060708;padding:28px 30px;box-shadow:0 24px 70px rgba(0,0,0,.55);position:relative;overflow:hidden}
.boot-card:before{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(138,169,204,.055),transparent);transform:translateX(-100%);animation:sweep 2.2s infinite}
@keyframes sweep{to{transform:translateX(100%)}}
.boot-kicker{font-size:11px;letter-spacing:.20em;text-transform:uppercase;color:#76808d;font-weight:750}
.boot-title{font-size:28px;letter-spacing:-.035em;color:#f6f8fa;font-weight:780;margin-top:8px}
.boot-stage{font-size:13px;color:#a6afb9;margin-top:8px}
.boot-graph{height:110px;margin:24px 0 18px;border-top:1px solid #15181d;border-bottom:1px solid #15181d;position:relative;display:flex;align-items:flex-end;gap:10px;padding:18px 12px}
.boot-bar{flex:1;max-width:34px;border-radius:4px 4px 1px 1px;background:#26313d;transform-origin:bottom;animation:bar 1.25s ease-in-out infinite alternate}
.boot-bar:nth-child(2){animation-delay:.12s}.boot-bar:nth-child(3){animation-delay:.24s}.boot-bar:nth-child(4){animation-delay:.36s}.boot-bar:nth-child(5){animation-delay:.48s}.boot-bar:nth-child(6){animation-delay:.60s}.boot-bar:nth-child(7){animation-delay:.72s}.boot-bar:nth-child(8){animation-delay:.84s}.boot-bar:nth-child(9){animation-delay:.96s}.boot-bar:nth-child(10){animation-delay:1.08s}
@keyframes bar{from{transform:scaleY(.35);opacity:.45}to{transform:scaleY(1);opacity:1}}
.boot-line{position:absolute;left:12px;right:12px;top:18px;height:70px}
.boot-line polyline{fill:none;stroke:#8aa9cc;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:320;stroke-dashoffset:320;animation:draw 2.1s ease-in-out infinite}
@keyframes draw{0%{stroke-dashoffset:320;opacity:.25}65%{stroke-dashoffset:0;opacity:1}100%{stroke-dashoffset:0;opacity:.35}}
.boot-pipeline{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.boot-node{font-size:10px;color:#717b87;border:1px solid #1e2228;border-radius:999px;padding:7px 8px;text-align:center;animation:pulse 1.8s infinite}.boot-node:nth-child(2){animation-delay:.18s}.boot-node:nth-child(3){animation-delay:.36s}.boot-node:nth-child(4){animation-delay:.54s}.boot-node:nth-child(5){animation-delay:.72s}
@keyframes pulse{0%,100%{border-color:#1e2228;color:#717b87}50%{border-color:#465362;color:#c3ccd5}}
.boot-foot{margin-top:18px;font-size:11px;color:#626b76;display:flex;justify-content:space-between}
</style>
"""
st.markdown(BOOT_CSS, unsafe_allow_html=True)
loader = st.empty()


def render_loader(stage: str, detail: str):
    loader.markdown(
        f"""
        <div class="boot-wrap">
          <div class="boot-card">
            <div class="boot-kicker">JalDrishti AI · Intelligence Runtime</div>
            <div class="boot-title">Building the water-risk picture</div>
            <div class="boot-stage"><b>{stage}</b> — {detail}</div>
            <div class="boot-graph">
              <div class="boot-bar" style="height:28%"></div><div class="boot-bar" style="height:55%"></div><div class="boot-bar" style="height:38%"></div><div class="boot-bar" style="height:72%"></div><div class="boot-bar" style="height:51%"></div><div class="boot-bar" style="height:86%"></div><div class="boot-bar" style="height:63%"></div><div class="boot-bar" style="height:94%"></div><div class="boot-bar" style="height:70%"></div><div class="boot-bar" style="height:82%"></div>
              <svg class="boot-line" viewBox="0 0 620 70" preserveAspectRatio="none"><polyline points="0,58 68,49 136,55 204,34 272,42 340,21 408,31 476,13 544,25 620,10"/></svg>
            </div>
            <div class="boot-pipeline"><div class="boot-node">TELEMETRY</div><div class="boot-node">FEATURES</div><div class="boot-node">FORECAST</div><div class="boot-node">RISK MATRIX</div><div class="boot-node">VISUALS</div></div>
            <div class="boot-foot"><span>Near-real-time fusion + model fallback</span><span>Processing…</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_loader("Initializing runtime", "loading analytics libraries and model services")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components

from app.services import models, recommendations

# -----------------------------------------------------------------------------
# Product/portfolio visual system
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root{--bg:#000;--surface:#070809;--surface2:#0b0d10;--surface3:#101318;--line:#1d2228;--line2:#282e36;--text:#f7f8fa;--muted:#89929e;--muted2:#69727e;--accent:#91acc9;--accent2:#b2c0cf;--good:#9dbba6;--warn:#c8b188;--bad:#cf9999}
    html,body,[class*="css"]{font-family:Inter,"Segoe UI",Aptos,system-ui,-apple-system,sans-serif}
    .stApp,[data-testid="stAppViewContainer"]{background:radial-gradient(circle at 15% 20%,rgba(97,136,183,.07),transparent 26%),radial-gradient(circle at 86% 12%,rgba(88,112,145,.06),transparent 22%),#000;color:var(--text);position:relative}
    .analytics-bg{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden;background-image:linear-gradient(rgba(130,155,185,.028) 1px,transparent 1px),linear-gradient(90deg,rgba(130,155,185,.022) 1px,transparent 1px);background-size:52px 52px;mask-image:linear-gradient(to bottom,rgba(0,0,0,.92),rgba(0,0,0,.35));}
    .analytics-bg svg{position:absolute;width:155vw;height:44vh;left:-20vw;opacity:.17;filter:drop-shadow(0 0 10px rgba(137,169,207,.08))}
    .analytics-bg .line-a{top:4vh;animation:driftLineA 22s linear infinite}.analytics-bg .line-b{top:52vh;animation:driftLineB 28s linear infinite reverse;opacity:.11}
    .analytics-bg polyline{fill:none;stroke:#86a4c5;stroke-width:1.5;vector-effect:non-scaling-stroke;stroke-dasharray:9 8;animation:dashflow 8s linear infinite}
    .analytics-bg .barscape{position:absolute;right:2vw;bottom:-2vh;width:46vw;height:33vh;display:flex;align-items:flex-end;gap:1.1vw;opacity:.10;transform:skewX(-5deg)}
    .analytics-bg .barscape span{flex:1;min-width:8px;background:linear-gradient(180deg,rgba(151,181,214,.75),rgba(151,181,214,.06));border:1px solid rgba(151,181,214,.18);border-bottom:0;border-radius:8px 8px 0 0;animation:bgbar 5.2s ease-in-out infinite alternate;transform-origin:bottom}
    .analytics-bg .barscape span:nth-child(2n){animation-duration:6.6s}.analytics-bg .barscape span:nth-child(3n){animation-duration:4.4s}.analytics-bg .barscape span:nth-child(5n){animation-delay:-2.3s}
    .analytics-bg .pulse-orb{position:absolute;width:360px;height:360px;border-radius:50%;left:58%;top:24%;background:radial-gradient(circle,rgba(108,145,188,.065),transparent 62%);animation:orb 8s ease-in-out infinite}
    .analytics-bg .line-c{top:27vh;animation:driftLineC 17s ease-in-out infinite;opacity:.095;filter:blur(.1px)}
    .analytics-bg .line-d{top:73vh;animation:driftLineD 24s linear infinite;opacity:.075}
    .analytics-bg .line-c polyline{stroke:#b8c7d8;stroke-dasharray:3 11;stroke-width:1.15;animation-duration:5.5s}
    .analytics-bg .line-d polyline{stroke:#6f8daa;stroke-dasharray:14 12;stroke-width:1.2;animation-duration:11s}
    .analytics-bg .scanline{position:absolute;left:0;right:0;height:1px;top:-2%;background:linear-gradient(90deg,transparent,rgba(157,188,220,.16),rgba(157,188,220,.04),transparent);box-shadow:0 0 18px rgba(125,165,205,.12);animation:scanDown 12s linear infinite}
    .analytics-bg .ticker{position:absolute;left:-10vw;top:15vh;width:120vw;height:1px;border-top:1px dashed rgba(145,172,201,.07);animation:tickerShift 14s linear infinite}
    .analytics-bg .bar-left{position:absolute;left:1.5vw;top:18vh;width:19vw;height:22vh;display:flex;align-items:flex-end;gap:.55vw;opacity:.065;transform:perspective(600px) rotateY(11deg)}
    .analytics-bg .bar-left i{display:block;flex:1;background:linear-gradient(180deg,rgba(177,199,224,.78),rgba(120,150,181,.04));border-radius:4px 4px 0 0;animation:leftbar 3.9s ease-in-out infinite alternate;transform-origin:bottom}
    .analytics-bg .bar-left i:nth-child(2n){animation-duration:5.3s;animation-delay:-1.1s}.analytics-bg .bar-left i:nth-child(3n){animation-duration:4.6s;animation-delay:-2.2s}
    .analytics-bg .data-particles{position:absolute;inset:0;opacity:.18}
    .analytics-bg .data-particles b{position:absolute;width:3px;height:3px;border-radius:50%;background:#9db6cf;box-shadow:0 0 8px rgba(157,182,207,.35);animation:particleFloat 10s ease-in-out infinite}
    .analytics-bg .data-particles b:nth-child(2n){animation-duration:13s}.analytics-bg .data-particles b:nth-child(3n){animation-duration:16s}.analytics-bg .data-particles b:nth-child(4n){animation-delay:-5s}
    .analytics-bg .ring{position:absolute;width:520px;height:520px;border-radius:50%;right:-180px;top:8vh;border:1px solid rgba(137,169,207,.045);box-shadow:inset 0 0 0 70px rgba(137,169,207,.006),inset 0 0 0 140px rgba(137,169,207,.004);animation:ringSpin 35s linear infinite}
    @keyframes driftLineA{0%{transform:translateX(-8vw)}50%{transform:translateX(2vw) translateY(8px)}100%{transform:translateX(-8vw)}}
    @keyframes driftLineB{0%{transform:translateX(0)}50%{transform:translateX(-4vw) translateY(-10px)}100%{transform:translateX(0)}}
    @keyframes driftLineC{0%,100%{transform:translateX(-3vw) translateY(0) scaleY(.94)}35%{transform:translateX(3vw) translateY(-8px) scaleY(1.04)}70%{transform:translateX(0) translateY(6px) scaleY(.98)}}
    @keyframes driftLineD{0%{transform:translateX(-7vw)}100%{transform:translateX(7vw)}}
    @keyframes scanDown{0%{top:-3%;opacity:0}8%{opacity:1}92%{opacity:.7}100%{top:103%;opacity:0}}
    @keyframes tickerShift{0%{transform:translateX(-5vw)}100%{transform:translateX(5vw)}}
    @keyframes leftbar{from{transform:scaleY(.25);opacity:.35}to{transform:scaleY(1.12);opacity:1}}
    @keyframes particleFloat{0%,100%{transform:translate(0,0) scale(.75);opacity:.25}40%{transform:translate(24px,-34px) scale(1.4);opacity:.95}70%{transform:translate(-14px,-12px) scale(1);opacity:.55}}
    @keyframes ringSpin{to{transform:rotate(360deg)}}
    @keyframes dashflow{to{stroke-dashoffset:-68}}@keyframes bgbar{from{transform:scaleY(.55)}to{transform:scaleY(1.08)}}@keyframes orb{0%,100%{transform:scale(.8);opacity:.45}50%{transform:scale(1.2);opacity:1}}
    [data-testid="stAppViewContainer"]>.main,[data-testid="stSidebar"]{position:relative;z-index:1}
    [data-testid="stSidebar"]{background:#050506;border-right:1px solid var(--line)}
    [data-testid="stSidebar"] *{color:#d8dee5}
    [data-testid="stHeader"]{background:rgba(0,0,0,0)}
    .block-container{padding-top:1.15rem;padding-bottom:3.5rem;max-width:1540px}
    h1,h2,h3,h4{letter-spacing:-.025em;color:#f7f8fa} h1{font-weight:790!important} h2,h3{font-weight:680!important}
    p{color:#a6aeb8}
    .topbar{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #171b20;padding:2px 0 14px;margin-bottom:24px}
    .brand-mini{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#8b95a1;font-weight:760}.brand-mini b{color:#eef1f4}
    .version-chip{font-size:11px;color:#8d97a2;border:1px solid #20252b;background:#08090b;border-radius:999px;padding:6px 9px}
    .hero-grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(290px,.72fr);gap:22px;align-items:stretch;margin-bottom:18px}
    .hero-main{border:1px solid rgba(156,183,214,.17);background:radial-gradient(circle at 84% 14%,rgba(145,172,201,.12),transparent 34%),linear-gradient(135deg,rgba(13,17,22,.78),rgba(3,5,8,.55));backdrop-filter:blur(20px) saturate(125%);-webkit-backdrop-filter:blur(20px) saturate(125%);border-radius:18px;padding:34px 34px 30px;position:relative;overflow:hidden}
    .hero-main:after{content:"";position:absolute;right:-70px;bottom:-100px;width:260px;height:260px;border:1px solid rgba(145,172,201,.09);border-radius:50%;box-shadow:0 0 0 34px rgba(145,172,201,.025),0 0 0 70px rgba(145,172,201,.015)}
    .hero-kicker{font-size:11px;letter-spacing:.19em;text-transform:uppercase;color:#7f8995;font-weight:760;margin-bottom:13px}
    .hero-title{font-size:clamp(2.45rem,4.6vw,4.6rem);line-height:.98;letter-spacing:-.055em;font-weight:810;color:#f8fafc;margin:0;max-width:920px}
    .hero-title span{color:#9cb5d0}.hero-copy{max-width:820px;color:#8f99a5;font-size:1rem;line-height:1.65;margin-top:18px}
    .hero-meta{display:flex;gap:8px;flex-wrap:wrap;margin-top:22px}.pill{border:1px solid #252a31;background:#0b0d10;color:#afb7c1;border-radius:999px;padding:7px 10px;font-size:11px;font-weight:650}.pill.live:before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:#9dbba6;margin-right:7px;box-shadow:0 0 0 4px rgba(157,187,166,.06)}
    .hero-side{border:1px solid rgba(156,183,214,.16);background:linear-gradient(145deg,rgba(14,18,23,.72),rgba(5,7,10,.54));backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border-radius:18px;padding:22px;display:flex;flex-direction:column;justify-content:space-between}.side-label{font-size:10px;letter-spacing:.15em;text-transform:uppercase;color:#6f7985;font-weight:760}.side-number{font-size:3.2rem;letter-spacing:-.06em;color:#f6f8fa;font-weight:790;line-height:1;margin-top:10px}.side-caption{font-size:12px;color:#7d8793;margin-top:7px}.risk-track{height:5px;background:#15191e;border-radius:99px;overflow:hidden;margin:17px 0 8px}.risk-fill{height:100%;background:linear-gradient(90deg,#63778d,#b58f8f);border-radius:99px}.side-divider{height:1px;background:#191d22;margin:17px 0}.micro-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.micro-k{font-size:10px;color:#69737e;text-transform:uppercase;letter-spacing:.08em}.micro-v{font-size:15px;color:#dfe4ea;font-weight:680;margin-top:3px}
    .section-head{display:flex;justify-content:space-between;align-items:flex-end;margin-top:30px;margin-bottom:12px}.section-kicker{font-size:10px;text-transform:uppercase;letter-spacing:.17em;color:#69737f;font-weight:760}.section-title{font-size:1.35rem;color:#eef1f5;font-weight:720;letter-spacing:-.025em;margin-top:3px}.section-note{font-size:11px;color:#68727e;text-align:right;max-width:460px}
    .metric-card,.insight-card,.summary-card{background:linear-gradient(135deg,rgba(18,22,28,.72),rgba(5,7,10,.52));border:1px solid rgba(156,183,214,.16);border-radius:16px;padding:17px 18px;min-height:122px;box-shadow:inset 0 1px 0 rgba(255,255,255,.025),0 18px 50px rgba(0,0,0,.24);backdrop-filter:blur(18px) saturate(125%);-webkit-backdrop-filter:blur(18px) saturate(125%);transition:transform .2s ease,border-color .2s ease}.metric-card:hover,.insight-card:hover{transform:translateY(-2px);border-color:#303741}
    .metric-label{color:#707a86;font-size:10px;font-weight:760;letter-spacing:.12em;text-transform:uppercase}.metric-value{color:#f5f7fa;font-size:1.95rem;font-weight:770;letter-spacing:-.045em;margin-top:9px;line-height:1.05}.metric-note{color:#858f9b;font-size:11px;margin-top:9px;line-height:1.45}.insight-title{color:#eef1f4;font-size:.95rem;font-weight:710;margin-bottom:8px}.insight-text{color:#8f99a5;font-size:.84rem;line-height:1.58}.accent-text{color:#9cb5d0}.good-text{color:#a7c7b0}.warn-text{color:#d1bb92}.bad-text{color:#d7a0a0}
    .pipeline-shell{border:1px solid rgba(156,183,214,.13);background:rgba(8,11,15,.58);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-radius:14px;padding:12px 14px;margin:10px 0 4px;overflow:hidden}.pipeline-row{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;position:relative}.pipe-step{position:relative;border:1px solid #1e242a;background:#0a0c0f;border-radius:10px;padding:10px 11px;min-height:55px}.pipe-step:after{content:"→";position:absolute;right:-10px;top:17px;color:#3f4954;font-size:13px}.pipe-step:last-child:after{display:none}.pipe-name{font-size:9px;letter-spacing:.10em;color:#6d7783;text-transform:uppercase}.pipe-state{font-size:11px;color:#c4cbd3;margin-top:5px;font-weight:650}.pipe-dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:#9dbba6;margin-right:6px;animation:pipepulse 1.7s ease-in-out infinite}@keyframes pipepulse{0%,100%{opacity:.35}50%{opacity:1;box-shadow:0 0 0 4px rgba(157,187,166,.05)}}
    .callout{border-left:2px solid #7e98b4;background:#07090b;padding:13px 15px;border-radius:0 10px 10px 0;color:#9ba5b0;font-size:12px;line-height:1.55}.callout b{color:#edf1f5}
    .portfolio-strip{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:13px}.portfolio-item{border-top:1px solid #242a31;padding-top:10px}.portfolio-k{font-size:9px;text-transform:uppercase;letter-spacing:.12em;color:#626c77}.portfolio-v{font-size:12px;color:#b9c1ca;margin-top:4px}
    div[data-testid="stMetric"]{background:#090b0d;border:1px solid #1e2329;padding:.9rem 1rem;border-radius:14px}div[data-testid="stMetricLabel"] p{color:#7d8793;font-weight:650}div[data-testid="stMetricValue"]{color:#f5f7fa}
    [data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #1d2228;border-radius:12px;overflow:hidden}
    .stTabs [data-baseweb="tab-list"]{gap:.28rem;background:#050607;padding:.32rem;border:1px solid #1d2228;border-radius:12px;position:sticky;top:.4rem;z-index:8}.stTabs [data-baseweb="tab"]{border-radius:8px;color:#858f9b;padding:.52rem .82rem}.stTabs [aria-selected="true"]{background:#111419!important;color:#f4f6f8!important}
    .stButton>button{background:#111419;color:#edf1f5;border:1px solid #2a3038;border-radius:10px}.stButton>button:hover{border-color:#44505c;color:white}
    [data-testid="stExpander"]{background:#060708;border:1px solid #1c2127!important;border-radius:12px!important}
    hr{border-color:#171b20!important}.footer{border-top:1px solid #171b20;margin-top:34px;padding:18px 0 4px;display:flex;justify-content:space-between;color:#606a75;font-size:10px;letter-spacing:.04em}
    @media(prefers-reduced-motion:reduce){.analytics-bg *,.boot-card:before,.boot-bar,.boot-line polyline,.pipe-dot{animation:none!important}}
    @media(max-width:900px){.hero-grid{grid-template-columns:1fr}.portfolio-strip{grid-template-columns:1fr 1fr}.pipeline-row{grid-template-columns:1fr}.pipe-step:after{display:none}.section-note{display:none}}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("""
<div class="analytics-bg" aria-hidden="true">
  <svg class="line-a" viewBox="0 0 1400 360" preserveAspectRatio="none"><polyline points="0,275 90,248 180,262 270,205 360,228 450,150 540,184 630,112 720,142 810,92 900,125 990,67 1080,101 1170,48 1260,82 1400,32"/></svg>
  <svg class="line-b" viewBox="0 0 1400 360" preserveAspectRatio="none"><polyline points="0,90 110,126 220,104 330,165 440,138 550,204 660,176 770,236 880,218 990,268 1100,232 1210,292 1320,258 1400,306"/></svg>
  <svg class="line-c" viewBox="0 0 1400 360" preserveAspectRatio="none"><polyline points="0,236 70,212 145,225 215,172 286,190 356,145 430,158 502,102 578,126 650,83 720,109 795,64 870,96 942,55 1015,78 1090,40 1165,71 1240,34 1315,60 1400,22"/></svg>
  <svg class="line-d" viewBox="0 0 1400 360" preserveAspectRatio="none"><polyline points="0,130 84,152 168,121 252,174 336,143 420,198 504,162 588,214 672,181 756,230 840,196 924,249 1008,211 1092,260 1176,222 1260,274 1344,238 1400,255"/></svg>
  <div class="scanline"></div><div class="ticker"></div><div class="ring"></div>
  <div class="bar-left"><i style="height:32%"></i><i style="height:68%"></i><i style="height:45%"></i><i style="height:84%"></i><i style="height:57%"></i><i style="height:93%"></i><i style="height:64%"></i><i style="height:76%"></i></div>
  <div class="barscape"><span style="height:28%"></span><span style="height:44%"></span><span style="height:34%"></span><span style="height:58%"></span><span style="height:48%"></span><span style="height:76%"></span><span style="height:52%"></span><span style="height:86%"></span><span style="height:67%"></span><span style="height:94%"></span><span style="height:72%"></span><span style="height:82%"></span></div>
  <div class="data-particles"><b style="left:12%;top:26%"></b><b style="left:24%;top:66%"></b><b style="left:39%;top:18%"></b><b style="left:48%;top:78%"></b><b style="left:63%;top:42%"></b><b style="left:74%;top:22%"></b><b style="left:86%;top:61%"></b><b style="left:94%;top:34%"></b></div>
  <div class="pulse-orb"></div>
</div>
""", unsafe_allow_html=True)

PLOT_BG = "rgba(0,0,0,0)"
GRID = "#191e24"
TEXT = "#c8d0da"
MUTED = "#7f8997"
ACCENT = "#8faac7"
ACCENT_2 = "#b3c0ce"
GOOD = "#9dbba6"
WARN = "#c8b188"
BAD = "#c99393"


def style_figure(fig, height=390, legend=True):
    fig.update_layout(
        height=height,
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family='Inter, Segoe UI, sans-serif', color=TEXT, size=12),
        margin=dict(l=18, r=18, t=42, b=20),
        hoverlabel=dict(bgcolor="#111419", bordercolor="#2b3138", font_color="#f4f6f8"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0) if legend else dict(visible=False),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#242a31", tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#242a31", tickfont=dict(color=MUTED))
    return fig


def risk_tone(level):
    if level == "Safe": return "good-text"
    if level in ("Watch", "Moderate"): return "warn-text"
    return "bad-text"


def card(label, value, note="", value_class=""):
    st.markdown(f"""<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value {value_class}">{value}</div><div class="metric-note">{note}</div></div>""", unsafe_allow_html=True)


def fmt_mm3(v):
    return f"{v / 1e6:.2f} M m³"


def section(kicker, title, note=""):
    st.markdown(f"""<div class="section-head"><div><div class="section-kicker">{kicker}</div><div class="section-title">{title}</div></div><div class="section-note">{note}</div></div>""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Fast-path caches. Heavy state scans and network telemetry should not repeat on
# every Streamlit widget interaction. Scenario math remains immediate.
# -----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_districts():
    return models.districts()

@st.cache_data(ttl=3600, show_spinner=False)
def cached_state_scan(horizon):
    return models.state_scan(horizon)

@st.cache_data(ttl=900, show_spinner=False)
def cached_live_snapshot(district_name):
    return models.live_snapshot(district_name)

# -----------------------------------------------------------------------------
# Controls — compact, product-like configuration rail
# -----------------------------------------------------------------------------
render_loader("Reading Uttar Pradesh model registry", "indexing 75 districts, 18 divisions and live-data adapters")
districts_meta = cached_districts()
districts_all = [d["district"] for d in districts_meta]
divisions = ["All divisions"] + models.divisions()

with st.sidebar:
    st.markdown("## JalDrishti AI")
    st.caption("UP Water Intelligence Console · V5 Glass · Fast Runtime")
    st.markdown("---")
    st.markdown("#### Analysis scope")
    division = st.selectbox("Division", divisions)
    district_options = districts_all if division == "All divisions" else [d["district"] for d in districts_meta if d.get("division") == division]
    district = st.selectbox("District", district_options)
    live_mode = st.toggle("Near-real-time fusion", value=True, help="Uses current weather/rain signals when available and falls back safely to model-only mode.")
    refresh_minutes = st.select_slider("Refresh cadence", options=[5, 10, 15, 30, 60], value=15, format_func=lambda x: f"{x} min")
    months = st.slider("Forecast horizon", 1, 12, 3, format="%d months")
    st.markdown("---")
    with st.expander("Scenario lab", expanded=False):
        rain = st.slider("Rainfall change (%)", -50, 50, 0)
        temp = st.slider("Temperature change (°C)", -3.0, 5.0, 0.0, 0.5)
        reservoir_drop = st.slider("Reservoir storage drop (%)", 0, 40, 0)
        demand = st.slider("Overall demand change (%)", -20, 40, 0)
        agri = st.slider("Agricultural area change (%)", -20, 30, 0)
    with st.expander("Intervention lab", expanded=False):
        irrig = st.slider("Irrigation reduction (%)", 0, 40, 0)
        extra = st.number_input("Emergency supply (million m³)", min_value=0.0, max_value=20.0, value=0.0, step=0.5)
    st.markdown("---")
    st.caption("The console recalculates model outputs whenever scope or assumptions change.")

scenario = {
    "rainfall_pct_change": rain,
    "temperature_change_c": temp,
    "demand_pct_change": demand,
    "agri_area_pct_change": agri,
    "reservoir_pct_drop": reservoir_drop,
    "irrigation_reduction_pct": irrig,
    "extra_supply_m3": extra * 1_000_000,
}

# -----------------------------------------------------------------------------
# Data / model work with visible pipeline status
# -----------------------------------------------------------------------------
render_loader("Synchronizing intelligence", f"refreshing {district} telemetry and forecast features")
live_snapshot = cached_live_snapshot(district) if live_mode else None
forecast = models.forecast(district, months, scenario, use_live=live_mode, live_snapshot=live_snapshot)
fdf = pd.DataFrame(forecast)
fdf["date"] = pd.to_datetime(fdf["date"])
last, first = forecast[-1], forecast[0]
base_forecast = models.forecast(district, months, use_live=live_mode, live_snapshot=live_snapshot)
base_df = pd.DataFrame(base_forecast); base_df["date"] = pd.to_datetime(base_df["date"])
base_last = base_forecast[-1]

drivers = pd.DataFrame(models.explanation(district, months, use_live=live_mode, live_snapshot=live_snapshot, prediction=last))
rec = recommendations(district, months, use_live=live_mode, live_snapshot=live_snapshot)
rec_df = pd.DataFrame(rec["recommended"])
hist = models.df[models.df["district"] == district].copy().sort_values("date")
hist_24 = hist.tail(24)

render_loader("Building Uttar Pradesh risk matrix", "loading the optimized 75-district state scan")
state_scan = pd.DataFrame(cached_state_scan(months))
rank_df = state_scan[["district","division","risk_score","risk_level","deficit_pct","demand_m3","availability_m3","lat","lon"]].sort_values("risk_score", ascending=False).reset_index(drop=True)
rank = int(rank_df.index[rank_df["district"] == district][0]) + 1
view_rank_df = rank_df if division == "All divisions" else rank_df[rank_df["division"] == division].reset_index(drop=True)
state_counts = rank_df["risk_level"].value_counts().to_dict()
high_count = int((rank_df["risk_score"] >= 60).sum())
critical_count = int((rank_df["risk_score"] >= 80).sum())
state_avg_risk = float(rank_df["risk_score"].mean())
state_total_deficit = float(((rank_df["demand_m3"] - rank_df["availability_m3"]).clip(lower=0)).sum())
division_summary = rank_df.groupby("division", as_index=False).agg(avg_risk=("risk_score","mean"), max_risk=("risk_score","max"), avg_deficit=("deficit_pct","mean"), districts=("district","count")).sort_values("avg_risk", ascending=False)

# Derived intelligence
peak_row = fdf.loc[fdf["risk_score"].idxmax()]
peak_deficit_row = fdf.loc[fdf["deficit_pct"].idxmax()]
critical_rows = fdf[fdf["risk_score"] >= 60]
crisis_onset = critical_rows.iloc[0]["date"].strftime("%b %Y") if len(critical_rows) else "Not in horizon"
avg_risk = float(fdf["risk_score"].mean())
avg_deficit = float(fdf["deficit_pct"].mean())
end_gap = float(last["availability_m3"] - last["demand_m3"])
resilience = max(0.0, min(100.0, 100.0 - avg_risk))
scenario_risk_delta = round(last["risk_score"] - base_last["risk_score"], 1)
scenario_deficit_delta = round(last["deficit_pct"] - base_last["deficit_pct"], 1)
reservoir = float(last["features"]["reservoir_pct"])
groundwater = float(last["features"]["groundwater_depth_m"])
rainfall = float(last["features"]["rainfall_mm"])
temperature = float(last["features"]["temperature_c"])
future_month = last["features"]["month"]
same_month_hist = hist[hist["date"].dt.month == int(future_month)]
normal_rain = float(same_month_hist["rainfall_mm"].mean()) if len(same_month_hist) else float(hist["rainfall_mm"].mean())
rain_anomaly = ((rainfall - normal_rain) / normal_rain * 100) if normal_rain > 0 else 0
best_rec = rec_df.iloc[0]
risk_reduction = max(0.0, base_last["risk_score"] - float(best_rec["new_risk_score"]))
deficit_reduction = max(0.0, base_last["deficit_pct"] - float(best_rec["new_deficit_pct"]))

loader.empty()

# -----------------------------------------------------------------------------
# Portfolio header / case study identity
# -----------------------------------------------------------------------------
now_label = datetime.now().strftime("%d %b %Y · %H:%M")
data_mode = last.get("data_mode", "LIVE_FUSED" if live_mode else "MODEL_FALLBACK")
mode_label = "LIVE FUSION" if live_mode and data_mode == "LIVE_FUSED" else "MODEL FALLBACK" if live_mode else "MODEL MODE"

st.markdown(f"""
<div class="topbar"><div class="brand-mini"><b>JALDRISHTI AI</b> / WATER INTELLIGENCE CASE STUDY</div><div class="version-chip">V6 · OBSERVATION FUSION · {now_label}</div></div>
<div class="hero-grid">
  <div class="hero-main">
    <div class="hero-kicker">Smart India Hackathon · Decision Intelligence Product</div>
    <div class="hero-title">See the water crisis<br><span>before it arrives.</span></div>
    <div class="hero-copy">A state-scale water intelligence portfolio covering all 75 Uttar Pradesh districts. V6 prioritizes IMD current observations when available, uses Open-Meteo for short-range forecasting/fallback, and combines those signals with district forecasting, state-wide prioritization, explainable risk and intervention simulation.</div>
    <div class="hero-meta"><span class="pill live">{mode_label}</span><span class="pill">Uttar Pradesh · 75 districts</span><span class="pill">{district}</span><span class="pill">{months}-month horizon</span><span class="pill">Auto refresh · {refresh_minutes}m</span></div>
    <div class="portfolio-strip"><div class="portfolio-item"><div class="portfolio-k">Problem</div><div class="portfolio-v">Delayed visibility of district water stress</div></div><div class="portfolio-item"><div class="portfolio-k">Approach</div><div class="portfolio-v">Forecast + explain + simulate</div></div><div class="portfolio-item"><div class="portfolio-k">Primary user</div><div class="portfolio-v">UP state + district decision teams</div></div><div class="portfolio-item"><div class="portfolio-k">Output</div><div class="portfolio-v">Actionable risk intelligence</div></div></div>
  </div>
  <div class="hero-side">
    <div><div class="side-label">Projected risk at horizon</div><div class="side-number {risk_tone(last['risk_level'])}">{last['risk_score']:.0f}<span style="font-size:1rem;color:#717b87">/100</span></div><div class="side-caption">{last['risk_level']} risk · {fdf.iloc[-1]['date'].strftime('%B %Y')}</div><div class="risk-track"><div class="risk-fill" style="width:{min(100,last['risk_score']):.1f}%"></div></div></div>
    <div><div class="side-divider"></div><div class="micro-grid"><div><div class="micro-k">Deficit</div><div class="micro-v">{last['deficit_pct']:.1f}%</div></div><div><div class="micro-k">Priority</div><div class="micro-v">#{rank} / 75</div></div><div><div class="micro-k">Resilience</div><div class="micro-v">{resilience:.0f}/100</div></div><div><div class="micro-k">Crisis onset</div><div class="micro-v">{crisis_onset}</div></div></div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# Always-visible animated processing story
st.markdown(f"""
<div class="pipeline-shell"><div class="pipeline-row">
<div class="pipe-step"><div class="pipe-name">01 · Telemetry</div><div class="pipe-state"><span class="pipe-dot"></span>{'Synced' if live_mode else 'Reference'}</div></div>
<div class="pipe-step"><div class="pipe-name">02 · Feature engine</div><div class="pipe-state"><span class="pipe-dot"></span>Normalized</div></div>
<div class="pipe-step"><div class="pipe-name">03 · Forecast</div><div class="pipe-state"><span class="pipe-dot"></span>{months} months built</div></div>
<div class="pipe-step"><div class="pipe-name">04 · Risk matrix</div><div class="pipe-state"><span class="pipe-dot"></span>{len(rank_df)} districts scored</div></div>
<div class="pipe-step"><div class="pipe-name">05 · Decision layer</div><div class="pipe-state"><span class="pipe-dot"></span>Ready</div></div>
</div></div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Live telemetry / provenance
# -----------------------------------------------------------------------------
if live_mode and live_snapshot:
    weather = live_snapshot.get("weather", {})
    reservoir_live = live_snapshot.get("reservoir", {})
    health_df = pd.DataFrame(live_snapshot.get("health", []))
    updated = weather.get("updated_at")
    updated_label = updated.replace("T", " ")[:19] + " IST" if updated else "Unavailable"
    section("01 · Signal layer", "Live telemetry & provenance", "Fresh signals are separated from periodic/reference inputs so the system never pretends every source is live.")
    imd = weather.get("imd", {})
    om = weather.get("open_meteo", {})
    variance = weather.get("temperature_variance_c")
    l1,l2,l3,l4,l5,l6 = st.columns(6)
    with l1: card("Selected temperature", f"{weather.get('current_temperature_c',0):.1f} °C" if weather.get('current_temperature_c') is not None else "Offline", weather.get("observation_source","Weather source"))
    with l2: card("IMD observation", f"{imd.get('temperature_c'):.1f} °C" if imd.get('temperature_c') is not None else "Unavailable", imd.get("station") or "No matched station")
    with l3: card("Forecast model", f"{om.get('current_temperature_c'):.1f} °C" if om.get('current_temperature_c') is not None else "Offline", "Open-Meteo current estimate")
    with l4: card("Source variance", f"{variance:.1f} °C" if variance is not None else "N/A", f"Confidence · {weather.get('confidence','LOW')}", "warn-text" if variance is not None and variance > 2 else "good-text")
    with l5: card("Forecast rain", f"{weather.get('forecast_rain_mm',0):.1f} mm" if weather.get('forecast_rain_mm') is not None else "N/A", f"Next {weather.get('forecast_days',0)} days")
    with l6: card("Last refresh", updated_label.split(" ")[-2] if updated else "N/A", updated_label if updated else "Network fallback active")
    if variance is not None and variance > 2:
        st.markdown(f"""<div class="callout"><b>Weather-source variance detected.</b> IMD and Open-Meteo differ by <b>{variance:.1f} °C</b>. JalDrishti is using the <b>{weather.get('observation_source','selected')}</b> value for the current-temperature signal while retaining Open-Meteo for the short-range forecast.</div>""", unsafe_allow_html=True)
    r1,r2,r3 = st.columns(3)
    with r1: card("Rain · past 7 days", f"{weather.get('past_7d_rain_mm',0):.1f} mm" if weather.get('past_7d_rain_mm') is not None else "N/A", "Open-Meteo recent gridded signal")
    with r2:
        rp = reservoir_live.get("reservoir_pct")
        card("Reservoir observation", f"{rp:.1f}%" if rp is not None else "Estimated", reservoir_live.get("source","CWC adapter"))
    with r3: card("Weather confidence", weather.get("confidence","LOW"), "IMD preferred · forecast fallback retained")
    with st.expander("Source health · inspect provenance"):
        if not health_df.empty:
            show = health_df[["source","status","updated_at","age_minutes","detail"]].copy(); show.columns=["Source","Status","Updated at","Age (min)","Provenance / note"]
            st.dataframe(show,use_container_width=True,hide_index=True)
        st.caption("V6 prefers IMD current observations when a matching station/API response is available, while Open-Meteo supplies short-range forecast and fallback current estimates. Reservoir values are treated as observed only when a configured CWC-compatible input exists.")
    components.html(f"<script>setTimeout(function(){{window.parent.location.reload();}}, {refresh_minutes*60*1000});</script>",height=0)

# -----------------------------------------------------------------------------
# Executive snapshot + one-sentence decision takeaway
# -----------------------------------------------------------------------------
section("02 · Executive view", "What matters right now", "Selected-district intelligence plus a state-wide Uttar Pradesh pulse.")
s1,s2,s3,s4 = st.columns(4)
with s1: card("UP districts covered", "75 / 75", "State-wide model registry")
with s2: card("High-risk districts", str(high_count), "Risk score ≥ 60", "bad-text" if high_count else "good-text")
with s3: card("State mean risk", f"{state_avg_risk:.1f}/100", "Baseline state scan")
with s4: card("Projected state deficit", fmt_mm3(state_total_deficit), f"Aggregated at {months}-month horizon")
st.markdown("<br>", unsafe_allow_html=True)
m1,m2,m3,m4,m5 = st.columns(5)
with m1: card("Risk score", f"{last['risk_score']:.1f}/100", f"{last['risk_level']} at forecast horizon", risk_tone(last['risk_level']))
with m2: card("Water deficit", f"{last['deficit_pct']:.1f}%", f"{fmt_mm3(last['deficit_m3'])} unmet demand", "bad-text" if last['deficit_pct']>0 else "good-text")
with m3: card("Demand", fmt_mm3(last['demand_m3']), f"Projected · {fdf.iloc[-1]['date'].strftime('%b %Y')}")
with m4: card("Availability", fmt_mm3(last['availability_m3']), f"Gap {end_gap/1e6:+.2f} M m³")
with m5: card("Resilience", f"{resilience:.0f}/100", f"Mean horizon risk {avg_risk:.1f}", "good-text" if resilience>=60 else "warn-text")

trend_word = "worsens" if last['risk_score'] > first['risk_score'] + 2 else "improves" if last['risk_score'] < first['risk_score'] - 2 else "remains broadly stable"
st.markdown(f"""<div class="callout"><b>Executive takeaway.</b> {district}'s modeled risk <b>{trend_word}</b> across the selected horizon, ending at <b>{last['risk_score']:.1f}/100</b> with a <b>{last['deficit_pct']:.1f}%</b> water deficit. The highest modeled stress occurs in <b>{peak_row['date'].strftime('%B %Y')}</b>; the first recommended intervention is <b>{best_rec['intervention']}</b>.</div>""",unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Decision intelligence cards
# -----------------------------------------------------------------------------
section("03 · Interpretation", "Decision intelligence", "Explain timing, scenario impact, district priority and intervention value.")
i1,i2,i3,i4 = st.columns(4)
with i1:
    st.markdown(f"""<div class="insight-card"><div class="insight-title">Crisis onset window</div><div class="insight-text"><span class="accent-text"><b>{crisis_onset}</b></span><br>First forecast month at or above the high-risk decision threshold (60/100).</div></div>""",unsafe_allow_html=True)
with i2:
    st.markdown(f"""<div class="insight-card"><div class="insight-title">Peak stress window</div><div class="insight-text"><b>{peak_row['date'].strftime('%b %Y')}</b> reaches <span class="warn-text"><b>{peak_row['risk_score']:.1f}/100</b></span>. Peak deficit reaches {peak_deficit_row['deficit_pct']:.1f}%.</div></div>""",unsafe_allow_html=True)
with i3:
    delta_cls="bad-text" if scenario_risk_delta>0 else "good-text"; delta_word="higher" if scenario_risk_delta>0 else "lower" if scenario_risk_delta<0 else "unchanged"
    st.markdown(f"""<div class="insight-card"><div class="insight-title">Scenario effect</div><div class="insight-text">Risk is <span class="{delta_cls}"><b>{abs(scenario_risk_delta):.1f} points {delta_word}</b></span> versus baseline. Deficit shifts by {scenario_deficit_delta:+.1f} pp.</div></div>""",unsafe_allow_html=True)
with i4:
    st.markdown(f"""<div class="insight-card"><div class="insight-title">District priority</div><div class="insight-text"><b>#{rank} of {len(rank_df)}</b> in the current comparison set. Higher placement means earlier intervention attention.</div></div>""",unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Analytical portfolio tabs
# -----------------------------------------------------------------------------
section("04 · Analytical workspace", "Explore the evidence", "The same forecast is organized by story: trajectory → drivers → interventions → spatial priority → model trust.")
tab0,tab1,tab2,tab3,tab4,tab5 = st.tabs(["UP command center","Trajectory","Risk anatomy","Intervention studio","District network","Model trust"])

with tab0:
    st.markdown("### Uttar Pradesh water-risk command center")
    st.caption("State-wide baseline scan across all 75 districts. Live weather fusion is applied to the selected district; the full-state scan intentionally stays fast and comparable.")
    q1,q2,q3,q4 = st.columns(4)
    with q1: card("Critical", str(critical_count), "Risk ≥ 80", "bad-text" if critical_count else "good-text")
    with q2: card("High + critical", str(high_count), "Risk ≥ 60", "bad-text" if high_count else "good-text")
    with q3: card("Divisions monitored", "18", "Administrative grouping")
    with q4: card("Current scope", division, f"{len(view_rank_df)} districts shown")
    c1,c2=st.columns([1.4,1])
    with c1:
        mapdf=rank_df.copy()
        mfig=px.scatter_map(mapdf,lat="lat",lon="lon",size="risk_score",color="risk_score",hover_name="district",hover_data={"division":True,"risk_level":True,"deficit_pct":True,"lat":False,"lon":False},color_continuous_scale=[[0,"#58708a"],[.5,"#9aabc0"],[1,"#d2a2a2"]],size_max=25,zoom=5.0,center={"lat":26.85,"lon":80.95},map_style="carto-darkmatter")
        mfig.update_layout(height=520,paper_bgcolor="rgba(0,0,0,0)",margin=dict(l=0,r=0,t=0,b=0),coloraxis_colorbar=dict(title="Risk",tickfont=dict(color=MUTED)),font=dict(color=TEXT))
        st.plotly_chart(mfig,use_container_width=True,config={"displayModeBar":False})
    with c2:
        top15=view_rank_df.head(15).sort_values("risk_score")
        tfig=px.bar(top15,x="risk_score",y="district",orientation="h",text="risk_score",color="risk_score",color_continuous_scale=[[0,"#607991"],[1,"#c39595"]])
        tfig.update_traces(texttemplate="%{text:.1f}",textposition="outside"); tfig.update_xaxes(range=[0,100],title="Risk score"); tfig.update_yaxes(title=None); style_figure(tfig,520,legend=False); tfig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(tfig,use_container_width=True,config={"displayModeBar":False})
    a,b=st.columns([1.15,1])
    with a:
        ds=division_summary.sort_values("avg_risk")
        dfig=px.bar(ds,x="avg_risk",y="division",orientation="h",text="avg_risk",color="avg_risk",color_continuous_scale=[[0,"#5e758c"],[1,"#c39a9a"]])
        dfig.update_traces(texttemplate="%{text:.1f}",textposition="outside"); dfig.update_xaxes(range=[0,100],title="Average risk"); dfig.update_yaxes(title=None); style_figure(dfig,500,legend=False); dfig.update_layout(coloraxis_showscale=False)
        st.caption("Division-level baseline risk")
        st.plotly_chart(dfig,use_container_width=True,config={"displayModeBar":False})
    with b:
        level_order=["Safe","Watch","Moderate","High","Critical"]
        mix=pd.DataFrame({"Risk level":level_order,"Districts":[state_counts.get(x,0) for x in level_order]})
        pfig=px.pie(mix,names="Risk level",values="Districts",hole=.66,color_discrete_sequence=[GOOD,"#8faac7",WARN,"#b98f8f",BAD])
        pfig.update_traces(textinfo="label+value",textfont=dict(color=TEXT)); pfig.update_layout(showlegend=False); style_figure(pfig,500,legend=False)
        st.caption("State risk distribution")
        st.plotly_chart(pfig,use_container_width=True,config={"displayModeBar":False})
    state_table=view_rank_df.copy(); state_table.insert(0,"Priority",range(1,len(state_table)+1)); state_table=state_table[["Priority","district","division","risk_score","risk_level","deficit_pct"]]; state_table.columns=["Priority","District","Division","Risk score","Risk level","Deficit %"]
    st.dataframe(state_table,use_container_width=True,hide_index=True,height=430)

with tab1:
    left,right = st.columns([1.45,.8])
    with left:
        long=fdf.melt(id_vars="date",value_vars=["demand_m3","availability_m3"],var_name="Series",value_name="m3"); long["Series"]=long["Series"].map({"demand_m3":"Demand","availability_m3":"Availability"})
        fig=px.line(long,x="date",y="m3",color="Series",markers=True,color_discrete_map={"Demand":ACCENT,"Availability":ACCENT_2})
        fig.update_traces(line=dict(width=2.7),marker=dict(size=7)); fig.update_yaxes(title="Water volume (m³)"); fig.update_xaxes(title=None); style_figure(fig,430)
        st.caption("Forecast demand versus modeled availability")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    with right:
        rfig=go.Figure(); rfig.add_trace(go.Scatter(x=fdf["date"],y=fdf["risk_score"],mode="lines+markers",name="Risk",line=dict(color=ACCENT,width=2.5),marker=dict(size=7),fill="tozeroy",fillcolor="rgba(143,170,199,.07)")); rfig.add_hrect(y0=60,y1=100,fillcolor="rgba(201,147,147,.055)",line_width=0); rfig.add_hline(y=60,line_dash="dot",line_color="#6d5555",annotation_text="High-risk threshold"); rfig.update_yaxes(range=[0,100],title="Risk score"); rfig.update_xaxes(title=None); style_figure(rfig,430,legend=False)
        st.caption("Risk trajectory")
        st.plotly_chart(rfig,use_container_width=True,config={"displayModeBar":False})
    c1,c2=st.columns([1.35,1])
    with c1:
        hist_chart=hist_24[["date","water_demand_m3","available_water_m3"]].copy(); hist_long=hist_chart.melt("date",var_name="Series",value_name="m3"); hist_long["Series"]=hist_long["Series"].map({"water_demand_m3":"Historical demand","available_water_m3":"Historical availability"})
        hfig=px.line(hist_long,x="date",y="m3",color="Series",color_discrete_map={"Historical demand":"#6f839e","Historical availability":"#89939f"}); hfig.update_traces(line=dict(width=1.8)); hfig.update_xaxes(title=None); hfig.update_yaxes(title="m³"); style_figure(hfig,315)
        st.caption("Historical context · last 24 observations")
        st.plotly_chart(hfig,use_container_width=True,config={"displayModeBar":False})
    with c2:
        gapdf=fdf.copy(); gapdf["gap_m3"]=(gapdf["availability_m3"]-gapdf["demand_m3"])/1e6
        gfig=go.Figure(go.Bar(x=gapdf["date"],y=gapdf["gap_m3"],marker_color=[GOOD if x>=0 else BAD for x in gapdf["gap_m3"]])); gfig.add_hline(y=0,line_color="#505963",line_width=1); gfig.update_yaxes(title="Supply gap (million m³)"); gfig.update_xaxes(title=None); style_figure(gfig,315,legend=False)
        st.caption("Supply-demand balance · positive means buffer")
        st.plotly_chart(gfig,use_container_width=True,config={"displayModeBar":False})
    table=fdf[["date","demand_m3","availability_m3","deficit_m3","deficit_pct","risk_score","risk_level"]].copy(); table["date"]=table["date"].dt.strftime("%b %Y"); table["demand_m3"]=table["demand_m3"].map(fmt_mm3); table["availability_m3"]=table["availability_m3"].map(fmt_mm3); table["deficit_m3"]=table["deficit_m3"].map(fmt_mm3); table.columns=["Month","Demand","Availability","Deficit","Deficit %","Risk score","Risk level"]
    st.dataframe(table,use_container_width=True,hide_index=True)

with tab2:
    left,right=st.columns([1.15,1])
    with left:
        dplot=drivers.sort_values("contribution_pct",ascending=True); dfig=px.bar(dplot,x="contribution_pct",y="factor",orientation="h",text="contribution_pct",color_discrete_sequence=[ACCENT]); dfig.update_traces(texttemplate="%{text:.1f}%",textposition="outside",marker_line_width=0); dfig.update_xaxes(title="Contribution (%)",range=[0,max(100,dplot["contribution_pct"].max()*1.18)]); dfig.update_yaxes(title=None); style_figure(dfig,410,legend=False); st.caption("Explainable risk-driver contribution"); st.plotly_chart(dfig,use_container_width=True,config={"displayModeBar":False})
    with right:
        top_driver=drivers.iloc[0]
        st.markdown(f"""<div class="summary-card"><div class="metric-label">Dominant risk driver</div><div class="metric-value accent-text" style="font-size:1.5rem">{top_driver['factor']}</div><div class="metric-note">Estimated contribution: {top_driver['contribution_pct']:.1f}% of modeled stress drivers.</div></div>""",unsafe_allow_html=True); st.markdown("<br>",unsafe_allow_html=True)
        a,b=st.columns(2)
        with a: card("Reservoir storage",f"{reservoir:.1f}%","Forecast-horizon storage")
        with b: card("Groundwater depth",f"{groundwater:.1f} m","Deeper level = greater stress")
        c,d=st.columns(2)
        with c: card("Rainfall anomaly",f"{rain_anomaly:+.1f}%",f"vs historical {pd.Timestamp(last['date']).strftime('%B')} average","bad-text" if rain_anomaly<-10 else "good-text")
        with d: card("Temperature",f"{temperature:.1f} °C","Forecast feature value")

with tab3:
    comp=rec_df.copy(); comp["risk_reduction"]=base_last["risk_score"]-comp["new_risk_score"]; comp["deficit_reduction"]=base_last["deficit_pct"]-comp["new_deficit_pct"]
    st.markdown(f"""<div class="summary-card"><div class="metric-label">Recommended first action</div><div class="metric-value accent-text" style="font-size:1.55rem">{best_rec['intervention']}</div><div class="metric-note">Modeled improvement: risk −{risk_reduction:.1f} points · deficit −{deficit_reduction:.1f} percentage points.</div></div>""",unsafe_allow_html=True); st.markdown("<br>",unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1:
        ifig=px.bar(comp.sort_values("risk_reduction"),x="risk_reduction",y="intervention",orientation="h",text="risk_reduction",color_discrete_sequence=[GOOD]); ifig.update_traces(texttemplate="−%{text:.1f}",textposition="outside"); ifig.update_xaxes(title="Risk-score reduction"); ifig.update_yaxes(title=None); style_figure(ifig,365,legend=False); st.plotly_chart(ifig,use_container_width=True,config={"displayModeBar":False})
    with c2:
        xfig=go.Figure(); xfig.add_trace(go.Bar(name="New risk",x=comp["intervention"],y=comp["new_risk_score"],marker_color=ACCENT)); xfig.add_hline(y=base_last["risk_score"],line_dash="dot",line_color="#89939f",annotation_text="Baseline"); xfig.update_yaxes(range=[0,100],title="Risk score"); xfig.update_xaxes(title=None,tickangle=-22); style_figure(xfig,365,legend=False); st.plotly_chart(xfig,use_container_width=True,config={"displayModeBar":False})
    display_rec=rec_df.copy(); display_rec.columns=["Intervention","New deficit %","New risk score","New risk level"]; st.dataframe(display_rec,use_container_width=True,hide_index=True)

with tab4:
    c1,c2=st.columns([1.18,1])
    with c1:
        mapdf=rank_df.copy()
        mfig=px.scatter_map(mapdf,lat="lat",lon="lon",size="risk_score",color="risk_score",hover_name="district",hover_data={"risk_level":True,"deficit_pct":True,"lat":False,"lon":False},color_continuous_scale=[[0,"#4f5965"],[.5,"#8ba1bb"],[1,"#b78e8e"]],size_max=32,zoom=5.2,center={"lat":float(mapdf["lat"].mean()),"lon":float(mapdf["lon"].mean())},map_style="carto-darkmatter"); mfig.update_layout(height=455,paper_bgcolor=PLOT_BG,margin=dict(l=0,r=0,t=0,b=0),coloraxis_colorbar=dict(title="Risk",tickfont=dict(color=MUTED)),font=dict(color=TEXT)); st.caption("District risk surface"); st.plotly_chart(mfig,use_container_width=True,config={"displayModeBar":False})
    with c2:
        rdf=view_rank_df.head(25).copy(); rdf["risk_label"]=rdf["risk_score"].map(lambda x:f"{x:.1f}"); rbar=px.bar(rdf.sort_values("risk_score"),x="risk_score",y="district",orientation="h",text="risk_label",color_discrete_sequence=[ACCENT_2]); rbar.update_traces(textposition="outside"); rbar.update_xaxes(title="Risk score",range=[0,100]); rbar.update_yaxes(title=None); style_figure(rbar,455,legend=False); st.caption("Priority ranking"); st.plotly_chart(rbar,use_container_width=True,config={"displayModeBar":False})
    rank_show=view_rank_df.copy(); rank_show.insert(0,"Priority",range(1,len(rank_show)+1)); rank_show=rank_show[["Priority","district","division","risk_score","risk_level","deficit_pct"]]; rank_show.columns=["Priority","District","Division","Risk score","Risk level","Deficit %"]; st.dataframe(rank_show,use_container_width=True,hide_index=True,height=430)

with tab5:
    dm=models.metrics.get("demand",{}); am=models.metrics.get("availability",{})
    v1,v2,v3,v4=st.columns(4)
    with v1: card("Demand R²",f"{dm.get('r2',0):.3f}","Held-out validation fit")
    with v2: card("Availability R²",f"{am.get('r2',0):.3f}","Held-out validation fit")
    with v3: card("Demand MAE",fmt_mm3(dm.get("mae",0)),"Mean absolute error")
    with v4: card("Availability MAE",fmt_mm3(am.get("mae",0)),"Mean absolute error")
    st.markdown("<br>",unsafe_allow_html=True)
    left,right=st.columns([1.2,1])
    with left:
        st.markdown("### How the product reasons")
        st.markdown("""
        **1. Signal acquisition** — recent weather/rainfall and configured reservoir observations are read with provenance.  
        **2. Feature engineering** — current signals are fused with historical demand, population, agriculture and seasonal structure.  
        **3. Dual forecasting** — demand and availability are projected separately.  
        **4. Stress calculation** — deficit, reservoir stress and groundwater stress become a district risk score.  
        **5. Decision layer** — drivers are explained, districts are ranked, and interventions are simulated.
        """)
    with right:
        st.markdown("### Prototype boundaries")
        st.markdown("""
        - Forecasts are **model estimates**, not official advisories.
        - The included 75-district Uttar Pradesh historical baseline is **synthetic demonstration data**; district coordinates are used for the live weather adapter.
        - Current weather uses an IMD-first observation policy with Open-Meteo forecast/fallback; slower datasets remain clearly labeled periodic/reference/estimated.
        - Production deployment requires validated official IMD/CWC/CGWB/agriculture/population pipelines.
        - Intervention outputs are decision-support simulations, not automated operating orders.
        """)

st.markdown(f"""<div class="footer"><span>JalDrishti AI V6 · Observation Fusion · Uttar Pradesh · Predict → Explain → Prioritize → Intervene</span><span>{district} · {mode_label} · refreshed {now_label}</span></div>""",unsafe_allow_html=True)
