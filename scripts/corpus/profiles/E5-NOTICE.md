# Experimental E5 quantization

Derived from `intfloat/multilingual-e5-base`, by the E5 authors at Microsoft,
under the MIT license. The upstream notice is in `E5-LICENSE.txt`.

- Model card: https://huggingface.co/intfloat/multilingual-e5-base/blob/d128750597153bb5987e10b1c3493a34e5a4502a/README.md
- E5 source and license: https://github.com/microsoft/unilm/tree/master/e5
- Source FP32 graph: `onnx/model.onnx`, revision `d128750597153bb5987e10b1c3493a34e5a4502a`.
- Source SHA256: `84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa`.

This derived graph uses ONNX Runtime dynamic U8U8 quantization, per-channel
weights and the full unsigned range. Exact tool versions and parameters are
recorded in `quantization.json`. Tokenizer, prefixes, attention-mask mean
pooling and L2 normalization remain those of the pinned E5 profile.

This release is an experimental, checksummed model candidate. It is not a
sealed corpus catalog or evidence of legal retrieval quality. The workflow
reports GitHub's actual immutable-release flag and never substitutes this
publication for the corpus store's native immutability requirement.
