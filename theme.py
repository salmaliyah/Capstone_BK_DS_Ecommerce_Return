"""Lovable (ReturnIQ) look: pastel tones, cards, bar rows."""
import html
import streamlit as st

TONES = {"sky": ("#E4F2FF", "#0E55A0"), "mint": ("#DDF8EC", "#12614A"), "peach": ("#FFEBDD", "#98450F"),
         "lilac": ("#F4ECFD", "#65409F"), "rose": ("#FFE9EC", "#A32D3C")}
CSS = """<style>.block-container{max-width:80rem;padding-top:3.5rem}
.card{border:1px solid #E2E7F0;border-radius:20px;padding:20px;margin-bottom:12px;box-shadow:0 8px 24px -14px rgba(19,44,92,.18)}
.tile{width:40px;height:40px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:18px}
.lbl{color:#5C6B8A;font-size:14px;margin-top:14px}.val{font-size:30px;font-weight:600}.hint{color:#5C6B8A;font-size:12px}
.crumb{display:flex;justify-content:space-between;border-bottom:1px solid #E2E7F0;padding-bottom:10px;margin-bottom:16px;color:#5C6B8A;font-size:14px}
.chip{background:#DDF8EC;color:#12614A;border-radius:20px;padding:2px 12px;font-size:12px}
.row{display:grid;grid-template-columns:2fr 3fr 4rem;gap:12px;align-items:center;font-size:14px;margin:12px 0}
.track{height:10px;background:#EEF1F7;border-radius:9px;overflow:hidden}.fill{height:10px;border-radius:9px;background:#3D86D6}
.hero{background:#132C5C;color:#fff;border-radius:20px;padding:24px;display:flex;flex-wrap:wrap;gap:28px;justify-content:space-between}
.hero small{color:#B9C8E6}.hero b{font-size:20px;display:block}</style>"""


def show(body):
    st.markdown(body, unsafe_allow_html=True)


def header(page, description):
    show(f'{CSS}<div class="crumb"><span>ReturnIQ / <b>{page}</b></span><span class="chip">● Voting Classifier</span></div>')
    st.title(page)
    st.caption(description)


def kpi(column, icon, tone, label, value, hint):
    bg, fg = TONES[tone]
    with column:
        show(f'<div class="card"><div class="tile" style="background:{bg};color:{fg}">{icon}</div>'
             f'<div class="lbl">{label}</div><div class="val">{value}</div><div class="hint">{hint}</div></div>')


def bars(title, rows, fmt="{:.1%}"):
    top = max((v for _, v in rows), default=0) or 1
    body = "".join(f'<div class="row"><span>{html.escape(str(k))}</span><div class="track"><div class="fill" '
                   f'style="width:{max(2, v / top * 100):.1f}%"></div></div><b>{fmt.format(v)}</b></div>' for k, v in rows)
    show(f'<div class="card"><b>{title}</b>{body}</div>')
