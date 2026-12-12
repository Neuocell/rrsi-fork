# Public RRSI research fork

Derived from google-research/rrsi at
`be50316e1db05914068a973f322770ef08ed7ba1` (Apache-2.0).
The historical imported root and upstream have identical tree
`530e312783dc91ce3604c2e62ca73df74009b11f`.

`main` preserves the reviewed runtime and infrastructure changes; `feat/rrsi-v2`
preserves the v2.2 method branch. Research commits were replayed with their merge
parents preserved. Author identities use generic research attribution; upstream
commits and copyright headers are unchanged. Private endpoint/auth-file access in
the scaled runner is replaced with caller-supplied OPENAI_API_KEY/OPENAI_BASE_URL
and repository-relative paths. Set these explicitly before live execution.

Use the companion [rsi-research-public](https://github.com/Neuocell/rsi-research-public) repository for protocols, 28 registered
experiments, Prism overlays and analysis. See its release manifest for exact public
commit mapping. Install with `python -m pip install -e ".[coding,dev]"` in a dedicated
Python environment; configure Docker/Harbor separately. No live experiments are
started by this export. Original experiment commit IDs are historical evidence;
cleaned equivalents are recorded in the main research repository.

See THIRD_PARTY_NOTICES.md and LICENSE. No runs, personal environments or
untracked recovery scripts are included.

Public fork: https://github.com/Neuocell/rrsi-fork
