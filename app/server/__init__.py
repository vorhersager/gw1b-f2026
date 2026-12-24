"""The API server of the GW model visualizer: a model registry, the standard API under /api/v1, and the built page.

    cd app && uvicorn server.main:app --port 7860

registry.py   the registry file (which model versions exist, where their files are)
sources.py    getting a version's files: a Hugging Face repository at a tag, or a local folder
timeline.py   the recorded training timeline of a version (the frames the 3D tower is coloured with)
engines/      the code that runs a network; one class per kind of network, one interface
trace.py      one traced completion, the same for every engine: what the page animates
traces.py     the last few traces, kept in memory for the attention and activation requests
models.py     what is loaded right now: one model in memory, loaded in the background
main.py       the eight requests of /api/v1 and the page
"""
