from pathlib import Path

import flashinfer


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if new in text:
        return
    if old not in text:
        raise RuntimeError(f"patch anchor not found in {path}: {old!r}")
    path.write_text(text.replace(old, new, 1))


root = Path(flashinfer.__file__).parent
data_csrc = root / "data" / "csrc"
decode_cpp = data_csrc / "sparse_mla_sm120_decode_dsv4.cu"
prefill_cpp = data_csrc / "sparse_mla_sm120_prefill.cu"
decode_python = root / "mla" / "_sparse_mla_sm120.py"

for num_heads in (8, 16, 32, 64, 128):
    old = (
        f"  DSV4_DISPATCH({num_heads}, 128)\n"
        f"  DSV4_DISPATCH({num_heads}, 512)"
    )
    new = (
        f"  DSV4_DISPATCH({num_heads}, 128)\n"
        f"  DSV4_DISPATCH({num_heads}, 256)\n"
        f"  DSV4_DISPATCH({num_heads}, 512)"
    )
    replace_once(decode_cpp, old, new)

decode_text = decode_python.read_text()
start = decode_text.index("_DECODE_DSV4_DISPATCH = frozenset(")
end = decode_text.index("\n)\n", start) + 3
dispatch_block = decode_text[start:end]
for num_heads in (8, 16, 32, 64, 128):
    old = f"        ({num_heads}, 128),\n        ({num_heads}, 512),"
    new = (
        f"        ({num_heads}, 128),\n"
        f"        ({num_heads}, 256),\n"
        f"        ({num_heads}, 512),"
    )
    if new not in dispatch_block:
        if old not in dispatch_block:
            raise RuntimeError(
                f"decode dispatch anchor not found for num_heads={num_heads}"
            )
        dispatch_block = dispatch_block.replace(old, new, 1)
decode_python.write_text(decode_text[:start] + dispatch_block + decode_text[end:])

replace_once(
    prefill_cpp,
    """  if (topk == 128)
    DISPATCH_BY_NH_CM(BF16, 128);
  else if (topk == 512)""",
    """  if (topk == 128)
    DISPATCH_BY_NH_CM(BF16, 128);
  else if (topk == 256)
    DISPATCH_BY_NH_CM(BF16, 256);
  else if (topk == 512)""",
)

print(f"Patched FlashInfer SM120 TOPK=256 dispatch under {root}")
