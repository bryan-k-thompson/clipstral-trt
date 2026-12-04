"""Triton Python backend: encoded image bytes (JPEG/PNG/...) -> FP32 pixel_values (3, 448, 448).

Matches the model's "squash" transform with use_cv2_resize=True: RGB uint8 / 255, cv2 INTER_AREA
resize of the float HWC array straight to 448x448 (aspect ratio not kept), then CLIP mean/std.
"""

import io

SIZE = 448
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def preprocess(blob: bytes):
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"), dtype=np.float32) / 255.0
    rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    rgb = (rgb - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


class TritonPythonModel:
    def execute(self, requests):
        import numpy as np
        import triton_python_backend_utils as pb_utils

        responses = []
        for request in requests:
            blobs = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy().reshape(-1)
            px = np.stack([preprocess(bytes(b)) for b in blobs])
            responses.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("pixel_values", px)]))
        return responses
