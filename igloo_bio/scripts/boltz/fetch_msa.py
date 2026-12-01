"""Fetch one MSA for the WT mature TEM-1 chain from the ColabFold server.

Example:
    python fetch_msa.py <query.fasta> <out_dir> [out_name.a3m]
"""
import sys
from pathlib import Path

from boltz.data.msa.mmseqs2 import run_mmseqs2

MAX_MSA_SEQS = 8192  # the production --max_msa_seqs; depth is reported both ways


def read_single_fasta(path: Path) -> tuple[str, str]:
    header, seq = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                msg = f"{path} holds more than one record; expected exactly one"
                raise ValueError(msg)
            header = line[1:]
        elif line:
            seq.append(line)
    if header is None or not seq:
        msg = f"{path} is not a readable FASTA"
        raise ValueError(msg)
    return header, "".join(seq)


def main() -> None:
    fasta = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    a3m_path = out_dir / (sys.argv[3] if len(sys.argv) > 3 else "wt_tem1.a3m")

    header, seq = read_single_fasta(fasta)
    print(f"query  : {fasta}")
    print(f"header : {header}")
    print(f"length : {len(seq)} aa")
    if len(seq) != 263:
        msg = f"expected the 263-residue mature chain, got {len(seq)}"
        raise ValueError(msg)

    print("\nquerying https://api.colabfold.com (one request; this can take minutes)")
    (a3m,) = run_mmseqs2(
        [seq],
        out_dir / "_server_cache",
        use_env=True,
        use_pairing=False,
    )
    a3m_path.write_text(a3m)

    # Depth and integrity. The first record must be the query itself: if the server
    # returned an alignment for something else, every downstream job inherits it.
    records, cur = [], None
    for line in a3m.splitlines():
        if line.startswith(">"):
            cur = []
            records.append(cur)
        elif line.strip() and cur is not None:
            cur.append(line.strip())
    seqs = ["".join(r) for r in records]
    query_row = "".join(c for c in seqs[0] if not c.islower())

    print(f"\nwrote  : {a3m_path}  ({a3m_path.stat().st_size / 1e6:.1f} MB)")
    print(f"depth  : {len(seqs)} sequences")
    print(f"         {min(len(seqs), MAX_MSA_SEQS)} used at --max_msa_seqs {MAX_MSA_SEQS}"
          f"{' (TRUNCATED)' if len(seqs) > MAX_MSA_SEQS else ''}")
    if query_row != seq:
        print(f"\nFAIL: a3m row 0 is not the query\n  expected {seq}\n  got      {query_row}")
        sys.exit(1)
    print("row 0  : matches the query sequence exactly")
    if len(seqs) < 1000:
        print(f"\nWARNING: depth {len(seqs)} is shallow for TEM-1, which is very well "
              "represented. Treat this as a failed search, not a result.")
        sys.exit(1)


if __name__ == "__main__":
    main()
