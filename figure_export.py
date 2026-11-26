"""Export a vector PDF and rasterize its exact page to a matching PNG."""

from pathlib import Path
import subprocess


def export_png(pdf_path, pixel_size=None):
    """Rasterize the PDF at 600 dpi with Poppler, optionally fixing its pixel grid."""
    pdf_path = Path(pdf_path)
    command = ["pdftocairo", "-png", "-singlefile", "-cropbox", "-r", "600"]
    if pixel_size is not None:
        width, height = pixel_size
        command.extend(["-scale-to-x", str(width), "-scale-to-y", str(height)])
    command.extend([str(pdf_path), str(pdf_path.with_suffix(""))])
    subprocess.run(command, check=True)


def save_figure(figure, pdf_path, **layout):
    """Save both publication formats with the same cropping and font layout."""
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path, **layout)
    export_png(pdf_path)
