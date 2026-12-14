# Semantic Movie Understanding V1

This extends the existing source-bound Story First graph. It does not create an alternate planner, alter source timestamps, or authorize paid AI.

## Runtime

- Build one retrieval profile per source event from complete canonical units, deduplicated across moment alternatives, plus current event-context estimates and source-verified visual descriptions. No scene is considered renderable solely because it has an index entry. Visual-only production assembly is not implemented by this stage.
- Default: structured bilingual cue hints + existing lexical matching + temporal coverage probes. Context labels and character names are estimates, not verified identities.
- Optional: local multilingual sentence embeddings, normalized and pooled per event, with up to eight neighbors. Chunk sampling is bounded to 12 complete dialogue units and four context/visual snippets per event, each at most 320 characters. These snippets are retrieval inputs only; complete units remain in provider detail packets. Similarity is not causality.
- Hybrid relevance can find nonlexical event pairs and nominate distant context for a short seed; a small nonlexical quota prevents generic word matches from using all targeted slots; every candidate remains UNCONFIRMED until existing exact source-bound link review and whole-arc review where required. No fabricated dialogue, intervals or semantic edges.
- The model uses CPU and local files only, no remote code, no automatic model download, and safetensors weights. A missing dependency/model or failed encoder is an explicit structured-only fallback.
- Dense neighbor results are reused in a bounded in-process cache for two graph/model identities. No persistent vector cache yet; a process restart requires re-encoding. Model identity is derived from installed file metadata and dependency availability, not a byte-level attestation.
- No full vectors or full local index are sent to the dedicated provider prompt; the normal bounded packet transport and budget ledger remain in charge. The dedicated contract stores its local retrieval index for the short-seed expansion step.
- Existing Smart Reframe, Signature, source-run integrity, audio-only correction and frame accounting are unchanged.

## Enable the local model on Windows

Run in the existing PeakCut Python environment (no separate installation or venv required):

```powershell
python -m pip install -r requirements-semantic.txt
# Use the actual configured PEAKCUT_MODELS directory (default: data/models).
hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --local-dir data/models/semantic-multilingual-minilm --include config.json config_sentence_transformers.json modules.json sentence_bert_config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model 1_Pooling/config.json README.md
```

If the model directory is not the default, set PEAKCUT_SEMANTIC_MOVIE_MODEL_DIR in the existing environment or .env, then restart PeakCut. Use a reviewed model revision for production and record it in the validation report. The recommended model is the Apache-2.0 multilingual MiniLM model (384-dimensional vectors, about 471 MB of safetensors); only download the required files rather than the entire repository. The optional Python dependencies may be substantially larger. See https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 and https://sbert.net/docs/package_reference/sentence_transformer/model.html. No films or provider credits need to be purchased to test this local encoder.

Check the dedicated Story First contract's semantic_understanding report: mode HYBRID_DENSE and status LOCAL_EMBEDDINGS indicate the encoder actually ran. STRUCTURED_HINTS_ONLY and a reason indicate fallback. Do not call the latter neural semantic retrieval.

## Validation

Run the new semantic unit tests, existing Movie Story Graph, Story Arc Retrieval, Expansion, integration/transport suites, full tests/run.py before and after the change, compileall and git diff --check. Validate the installed encoder on multilingual paraphrases and unrelated controls, benchmark whole-film cold/warm runs on the target CPU, compare lexical baseline vs hybrid recall and candidate yield on multiple independent films, and generate a fresh Story First clip only with the user's existing authorized budget. Local model installation, live inference, full-film recall, artistic and production acceptance are separate gates; mock embeddings do not establish model quality.

## Branch validation snapshot

The isolated Python environment ran the exact Git blob versions of semantic_movie_understanding, story_arc_retrieval and story_arc_expansion with their three test files: 7/7 + 10/10 + 13/13, and compileall on those six files. GitHub DNS resolution prevented a full checkout; full application tests, integration/transport suites and actual model inference remain NOT RUN. The branch does not claim independent film or artistic acceptance.
