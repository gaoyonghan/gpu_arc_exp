import sys
from pathlib import Path


def configure_dinat():
    """Use the packaged DiNAT Transformers and the main PyTorch runtime."""
    import torch

    prefix = Path(sys.prefix)
    site = Path(
        f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    alternate = prefix.parent / "venv_tf" / site
    if "transformers" not in sys.modules and alternate.is_dir():
        main_site = str(prefix / site)
        position = sys.path.index(main_site) if main_site in sys.path else len(sys.path)
        sys.path.insert(position, str(alternate))
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.backends.cudnn.version()

    from natten import functional

    if not hasattr(functional, "natten2dqkrpb"):

        def qk(query, key, rpb, kernel_size, dilation):
            return functional.na2d_qk(
                query, key, kernel_size=kernel_size, dilation=dilation, rpb=rpb
            )

        functional.natten2dqkrpb = qk
    if not hasattr(functional, "natten2dav"):

        def av(attention, value, kernel_size, dilation):
            return functional.na2d_av(
                attention, value, kernel_size=kernel_size, dilation=dilation
            )

        functional.natten2dav = av
