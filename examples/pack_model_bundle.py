"""Package a local model manifest and its verified checkpoints for private transfer."""
import argparse
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from pka_calculator.prediction.bundle import ModelBundle
from pka_calculator.utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = args.manifest.absolute()
    bundle = ModelBundle.load(manifest)
    files = {manifest: manifest.name}
    for models in bundle.targets.values():
        for spec in (*models.structural, models.hybrid):
            if spec is None:
                continue
            relative = spec.checkpoint.relative_to(manifest.parent)
            if ".." in relative.parts:
                raise ValueError(f"Checkpoint path must stay inside the archive: {relative}")
            if sha256_file(spec.checkpoint) != spec.sha256:
                raise ValueError(f"Checksum mismatch: {spec.checkpoint}")
            files[spec.checkpoint] = relative.as_posix()
    with ZipFile(args.output, "x", compression=ZIP_STORED) as archive:
        for path, name in files.items():
            archive.write(path, name)
        archive.writestr("SHA256SUMS", "".join(
            f"{sha256_file(path)}  {name}\n" for path, name in sorted(files.items())
        ))


if __name__ == "__main__":
    main()
