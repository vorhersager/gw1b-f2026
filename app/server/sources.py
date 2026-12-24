"""Getting the files of a model version: a Hugging Face repository at a tag, or a local folder.

A repository holds, as the release guide publishes it:

    config.json, model.safetensors, tokenizer.json, tokenizer.model, tokenizer_config.json    the model (transformers)
    timeline/index.json, timeline/step-*.png, timeline/step-*.json     the training timeline (gw1b.viz.export --site)
    gw1b/config.yaml, gw1b/summary.json                                the trainer's own records of the run

The small files are fetched first, so the page can draw the tower while the weights are still on their way.
A private repository needs a read token in the environment variable HF_TOKEN (on a Space: a secret of that name).
"""
from __future__ import annotations

import os

from .registry import Source

LIGHT = ["config.json", "generation_config.json", "timeline/*", "gw1b/*"]
WEIGHTS = ["*.safetensors", "*.json", "tokenizer.model"]


class SourceError(RuntimeError):
    """The files of a model version cannot be read; the message is written for the person who runs the server."""


def fetch(source: Source, patterns: list[str]) -> str:
    """The local folder that holds the files matching `patterns` (downloaded if they are not cached yet)."""
    if source.path:
        if not os.path.isdir(source.path):
            raise SourceError(f"the folder {source.path} does not exist")
        return source.path
    from huggingface_hub import snapshot_download
    from huggingface_hub import errors as hf
    where = f"{source.repo} at {source.revision}"
    try:
        return snapshot_download(repo_id=source.repo, revision=source.revision, allow_patterns=patterns)
    except hf.RevisionNotFoundError as e:
        raise SourceError(f"{source.repo} has no tag or commit named {source.revision}") from e
    except hf.GatedRepoError as e:
        raise SourceError(f"{source.repo} is gated: accept its terms on huggingface.co with the account of the token") from e
    except hf.RepositoryNotFoundError as e:
        token = "The token in HF_TOKEN cannot read it." if os.environ.get("HF_TOKEN") else \
            "A private repository needs a read token in HF_TOKEN."
        raise SourceError(f"cannot read {source.repo}: the name is wrong or the repository is private. {token}") from e
    except hf.LocalEntryNotFoundError as e:
        raise SourceError(f"cannot reach huggingface.co to download {where}, and the files are not cached") from e
    except hf.HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        raise SourceError(f"huggingface.co answered {status or 'an error'} while downloading {where}") from e
    except OSError as e:
        raise SourceError(f"could not download {where}: {type(e).__name__}") from e
