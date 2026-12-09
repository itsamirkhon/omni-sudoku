"""Binary .sdif (Sudoku Diffusion) v1 weight export/load and C++20 parity fixtures."""

from export_sdif.exporter import (
    export_model_to_sdif,
    export_parity_fixture,
    load_model_from_sdif,
)
from export_sdif.format_spec import (
    ALIGNMENT,
    DTYPE_FLOAT32,
    HEADER_SIZE,
    SDIF_MAGIC,
    SDIF_VERSION,
    TENSOR_ENTRY_SIZE,
    SdifHeader,
    SdifTensorEntry,
    align_up,
)

__all__ = [
    "ALIGNMENT",
    "DTYPE_FLOAT32",
    "HEADER_SIZE",
    "SDIF_MAGIC",
    "SDIF_VERSION",
    "SdifHeader",
    "SdifTensorEntry",
    "TENSOR_ENTRY_SIZE",
    "align_up",
    "export_model_to_sdif",
    "export_parity_fixture",
    "load_model_from_sdif",
]
