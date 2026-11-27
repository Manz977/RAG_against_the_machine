
from pathlib import Path
import pathlib
from typing import List

from numpy import append

def discover_source_files(raw_directory: Path) -> List[Path]:
    supported_extensions = {".py", ".md", ".markdown", ".txt"}
  
    if not raw_directory.exists():
        raise FileNotFoundError(f"Directory not found at path: {raw_directory}")
  
    if not raw_directory.is_dir():
        raise NotADirectoryError(f"Path exists but is not a directory: {raw_directory}")
  
    source_files: List[Path] = []
  
    for file in raw_directory.rglob("*"):
        if file.is_file():
            if file.suffix.lower() in supported_extensions:
                source_files.append(file)
    source_files.sort()
    if not source_files:
        raise NotADirectoryError("ERROR: not supported files were found")
    return source_files
    