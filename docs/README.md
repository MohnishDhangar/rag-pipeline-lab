# RAG-Lab research and audits

## RC11 independent audit · 16 December 2026

[Read the analysis](rc11-audit/RC11-audit.md) · [View the PDF](rc11-audit/RC11-audit.pdf) · [Review the prompt](rc11-audit/RC11-prompt.md) · [Check the release priorities](rc11-audit/release-checks.csv) · [Download the evidence ZIP](rc11-audit/RC11-audit-evidence.zip?raw=true)

The review covers the supplied personal workspace snapshot identified as `389cca8ff5df7bfb82baefb1f8c484a6b5ccc5ed`. The code on this branch may differ. Compare [the answer](rc11-audit/answer.png) with [its source](rc11-audit/source.png) to see how a withdrawn result received a supported label.

The ZIP includes the report, prompt, screenshots, case-level results and offline replay scripts. See `rc11-audit/README.md` inside the ZIP for the required input archive, tokenizer and dependencies. This review used synthetic evidence without provider calls.

ZIP SHA-256
`afc9482b8b0f46e4d1b34ad873c5c37681de2ec3229d7abc3d9afdb21c062c4f`

## RC8 deployment-readiness audit · 15 December 2026

[Read the report](rc8-audit/RC8-audit.md) · [View the PDF](rc8-audit/RC8-audit.pdf) · [Get the complete evidence ZIP](rc8-audit/RC8-audit-evidence.zip?raw=true)

The audit covers the supplied RC8 archive identified as `60c156d40dd739a8c5b13c69d691f3448dfabc27`. Its findings apply to that snapshot. The code on this branch may differ.

The ZIP contains both reports, test scripts, case-level results, a release checklist and checksums. Start with `rc8-audit/README.md` inside the ZIP. Replaying the tests also requires the original RC8 analysis archive.

ZIP SHA-256
`f609b05b47c74224441ea2330df0c1f8ca9d1513046812f060865fc6213d4159`
