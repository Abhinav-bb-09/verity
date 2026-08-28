---
title: Verity
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app_gradio.py
pinned: false
---

# Verity

Agentic equity research over SEC EDGAR filings. Every number in every memo
resolves to a specific XBRL fact in a specific filing, or the system refuses
to produce the memo.

Local development uses `app.py` (Streamlit). This Space runs `app_gradio.py`,
a Gradio front end with the same underlying logic, built for Hugging Face
Spaces' Gradio SDK.
