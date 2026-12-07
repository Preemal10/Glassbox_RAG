# Copilot instructions

Follow `AGENTS.md` in the repository root for all rules, commands, and constraints.
Use `docs/ARCHITECTURE.md` for structure and interfaces, `docs/CONCEPTS.md` for terminology,
`docs/IMPLEMENTATION.md` for the current phase, and `SKILLS.md` for step-by-step recipes.

Key reminders:
- No paid APIs, no local model downloads, no Docker.
- Keep logic in `backend/`, shared settings and models in `core/`, persistence in `db/`, and Streamlit pages in `frontend/` thin; pages call backend services only.
- Write tests with every component. Use the mock LLM and TF-IDF embedder in tests.
- If unsure about an SDK method (Copilot SDK, LangGraph, qdrant-client), read the installed package instead of guessing.
