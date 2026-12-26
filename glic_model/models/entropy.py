"""GLIC entropy coding with the original CompressAI bitstream format."""

import torch
from compressai.entropy_models import GaussianConditional
from compressai.latent_codecs import GaussianConditionalLatentCodec


class IndexedGaussian(GaussianConditional):
    """Use a single scale lookup and reuse the host tables required by the coder."""

    _tables = None

    def build_indexes(self, scales):
        if scales.dtype != self.scale_table.dtype or not self.scale_table.numel():
            return super().build_indexes(scales)
        scales = self.lower_bound_scale(scales)
        # Left insertion reproduces <= at table boundaries. Omitting the last
        # threshold saturates large scales at the final valid index.
        return torch.bucketize(scales.contiguous(), self.scale_table[:-1], out_int32=True)

    def update(self):
        self._tables = None
        return super().update()

    def _load_from_state_dict(self, *args, **kwargs):
        self._tables = None
        return super()._load_from_state_dict(*args, **kwargs)

    def coding_tables(self):
        if self._tables is None:
            self._check_cdf_size()
            self._check_cdf_length()
            self._check_offsets_size()
            self._tables = (
                self._quantized_cdf.tolist(),
                self._cdf_length.reshape(-1).int().tolist(),
                self._offset.reshape(-1).int().tolist(),
            )
        return self._tables


class GLICGaussianCodec(GaussianConditionalLatentCodec):
    """Keep one native entropy stream per image and checkerboard pass."""

    def __init__(self):
        super().__init__(gaussian_conditional=IndexedGaussian(None), quantizer="ste")

    def _parameters_for_coding(self, ctx_params):
        scales, means = self._chunk(self.entropy_parameters(ctx_params))
        indexes = self.gaussian_conditional.build_indexes(scales)
        return indexes, means

    def compress(self, y, ctx_params):
        gc = self.gaussian_conditional
        indexes, means = self._parameters_for_coding(ctx_params)
        if y.shape != indexes.shape:
            raise ValueError("Latent and index shapes must match")
        symbols = gc.quantize(y, "symbols", means)
        tables = gc.coding_tables()
        strings = [
            gc.entropy_coder.encode_with_indexes(values, ids, *tables)
            for values, ids in zip(symbols.flatten(1).tolist(), indexes.flatten(1).tolist())
        ]
        # Reconstruct from exactly the symbols sent to the lossless coder.
        y_hat = gc.dequantize(symbols, means)
        return {"strings": [strings], "shape": y.shape[2:4], "y_hat": y_hat}

    def decompress(self, strings, shape, ctx_params, **kwargs):
        gc = self.gaussian_conditional
        indexes, means = self._parameters_for_coding(ctx_params)
        (streams,) = strings
        if len(streams) != indexes.size(0) or tuple(shape) != indexes.shape[2:]:
            raise ValueError("Stream count or shape does not match the predicted indexes")
        tables = gc.coding_tables()
        values = [
            gc.entropy_coder.decode_with_indexes(stream, ids, *tables)
            for stream, ids in zip(streams, indexes.flatten(1).tolist())
        ]
        symbols = indexes.new_tensor(values).reshape_as(indexes)
        return {"y_hat": gc.dequantize(symbols, means)}
