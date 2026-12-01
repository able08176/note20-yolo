"""Install the pinned Linux x86-64 toolchain into the project's .tools folder."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

TOOLS = Path(__file__).resolve().parents[1] / ".tools"
CACHE = TOOLS / "android-downloads"
GOOGLE = "https://dl.google.com/android/repository/"
TEMURIN = "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/"
# Google component archives were also checked against Google's SDK repository index.
# Temurin publishes the SHA-256 in its release metadata.
PACKAGES = [
    ("android-ndk-r27d", GOOGLE + "android-ndk-r27d-linux.zip",
     "601246087a682d1944e1e16dd85bc6e49560fe8b6d61255be2829178c8ed15d9"),
    ("android-platform-33", GOOGLE + "platform-33-ext3_r03.zip",
     "b32b10f787867987f03ae8e101d217e053a9065b7136379fb353b388379aed1d"),
    ("android-build-tools-34", GOOGLE + "build-tools_r34-linux.zip",
     "e858c4b60069d0431051b225d384413b1643e1289b00a4825aed347f25bd510f"),
    ("jdk17", TEMURIN + "OpenJDK17U-jdk_x64_linux_hotspot_17.0.21.1_2.tar.gz",
     "0b0ac5eab6db6abaec68c9913bcddb31321e5da411c45073d520d9c125e6f7b4"),
]


def install(package):
    directory, url, expected_hash = package
    target = TOOLS / directory
    if target.is_dir():
        return
    archive = CACHE / url.rsplit("/", 1)[1]
    with TemporaryDirectory(dir=CACHE) as scratch:
        stage = Path(scratch)
        downloaded = stage / archive.name
        source = archive
        if not archive.exists():
            subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--output",
                            str(downloaded), url], check=True)
            source = downloaded
        checksum = hashlib.sha256()
        with source.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != expected_hash:
            raise ValueError(f"Checksum mismatch for {source}")
        if source == downloaded:
            downloaded.replace(archive)
        unpack = stage / "unpacked"
        unpack.mkdir()
        if archive.suffix == ".zip":
            subprocess.run(["unzip", "-q", str(archive), "-d", str(unpack)], check=True)
        else:
            subprocess.run(["tar", "xzf", str(archive), "-C", str(unpack)], check=True)
        folder, = unpack.iterdir()
        folder.rename(target)
    print(f"{directory} ready", flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(PACKAGES)) as executor:
        list(executor.map(install, PACKAGES))
