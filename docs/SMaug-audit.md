# Smaug verification and standalone setup

## Local verification

On Windows, Python 3.12 and CPU PyTorch with two OpenMP threads, the pinned [Smaug snapshot](https://huggingface.co/abacusai/Smaug-AI-Image-Detector/tree/c7c95951e04a87b884a4ad479401b1128c3903bd) loaded from disk in 57.73 seconds. The model files occupy about 910 MB, including 878 MB of primary weights. The test process peaked at 2.52 GiB resident memory during image testing. These figures exclude downloading and text inference.

The adapter uses the publisher's RGB preprocessing, EXIF orientation, three 528-pixel views, mean logit and sigmoid. Flask compares the raw score to the configured threshold (default 0.5). The region, edit history and generator cannot be inferred from that scalar. Texture and metadata measurements are descriptive and do not determine the verdict.

| Test input | Raw AI score | Flask request time |
| --- | ---: | ---: |
| [NASA portrait](https://scikit-image.org/docs/0.21.x/api/skimage.data.html#skimage.data.astronaut) | 0.006982 | 38.13 s |
| [Diffusers text-to-image example](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/diffusers/autopipeline-text2img.png) | 0.999949 | 43.21 s |
| [Diffusers SDXL inpainting example](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/diffusers/inpaint-sdxl.png) | 0.999928 | 40.08 s |

The repeated portrait returned 0.006982 in 43.61 seconds. These are integration checks. Accuracy and confidence calibration require independent, representative data. Requests exceeding a 64:1 aspect ratio are rejected with 413 when Smaug is enabled to bound preprocessing memory.

## Combined site

Install `standalone/requirements.txt` and optionally `backend/detector-requirements.txt` in the same Python 3.12 environment. Set `TRUTHLENS_TEXT_ASSETS` to the installed pilot assets directory. It must contain the original `text-model`, `SmolLM2-135M`, and `SmolLM2-135M-Instruct` checkpoints and tokenizers. The example gallery additionally reads `detector-demo.json`. The text weights and demonstration data are external to Git. RapidOCR provides the OCR models.

Run `python -m standalone.smoke` from the repository root to check text inference, screenshot OCR and original draft comparison. Run `python -m standalone.server` for the combined site on loopback port 8788 (or the configured PORT). The image endpoint uses the same origin. The optional browser suite uses Playwright and defaults to port 8788, for example `python -m standalone.browser_checks chrome`. It needs an installed test browser. The standalone site contains the original draft comparison and omits experimental reference generation.

## Hosting assessment

The [Vercel function limits](https://vercel.com/docs/functions/limitations) rule out the full bundled runtime on Hobby. The 4.5 MB body cap also conflicts with 10 MiB uploads. A static frontend can connect directly to a separate HTTPS API with matching CORS configuration.

[Spaces CPU Basic](https://huggingface.co/docs/hub/en/spaces-overview) lists two CPUs, 16 GB RAM and 50 GB nonpersistent disk. A Docker Space would need a paid plan to create even though CPU Basic has no hourly charge. Allow for sleep, model downloads and cold starts. The combined text weights add about 1.04 GB of disk use. Measure combined peak memory and concurrent request latency on the target before sizing. No hosting tests or deployment were performed.
