from vllm.v1.engine.output_length_predictor import PromptFeatureExtractor


class _SemanticStub:
    def metadata(self):
        return {"pca_components": []}


def test_ministral_huggingface_cache_paths_resolve_to_trained_labels():
    lookup = {
        "ministral3-3b": 0,
        "ministral3-8b": 1,
        "ministral3-14b": 2,
        "__unknown__": 3,
    }
    extractor = PromptFeatureExtractor(
        model_lookup=lookup,
        semantic_projector=_SemanticStub(),
    )

    paths = {
        "/local/user/job/models--mistralai--Ministral-3-3B-Instruct-2512-BF16/"
        "snapshots/b6d637bef2393152b3da2b2fde72eecdee30557e": 0,
        "/local/user/job/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/"
        "snapshots/f6fae9795746f63c9be8344932f01275f3c63734": 1,
        "/local/user/job/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/"
        "snapshots/3cea74c1ebaf5ce5f5a2553de470e2ceab825142": 2,
    }
    for model_path, expected_index in paths.items():
        assert extractor.model_index(model_path) == expected_index
