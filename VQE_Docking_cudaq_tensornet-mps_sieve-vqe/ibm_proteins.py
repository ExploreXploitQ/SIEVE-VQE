# IBM Sieve-VQE protein selection. Uncomment the pairs you want to run.
# Format: (amino-acid sequence, PDB/protein ID). Entries run in list order.
# The launcher reads this as data; Python code is never executed.
# Qubit counts are calculated from each reduced Hamiltonian at runtime.

PROTEINS = [
    # ("VKDRS", "3ckz"),  # 5 residues
    # ("RYRDV", "3eax"),  # 5 residues
    # ("NIGGF", "4mo4"),  # 5 residues
    ("DGPHGM", "1e2k"),  # 6 residues
    # ("SIHSYS", "1hdq"),  # 6 residues
    # ("ATFTIT", "2v25"),  # 6 residues
    # ("IQFHFH", "3ibi"),  # 6 residues
    # ("GIKAVM", "3s0b"),  # 6 residues
    # ("LRKANG", "6czf"),  # 6 residues
    # ("QQTMLRV", "1qin"),  # 7 residues
    # ("HNDPGWI", "3dx3"),  # 7 residues
    # ("CDLCSVT", "5c28"),  # 7 residues
    # ("PWWERYQP", "1ppi"),  # 8 residues
    # ("VCHASAWD", "3nxq"),  # 8 residues
    # ("IEGVPESN", "3tcg"),  # 8 residues
    # ("SLTTPPLL", "4q87"),  # 8 residues
    # ("GSYSDVSI", "4xaq"),  # 8 residues
    # ("GGPNGWKV", "4zb8"),  # 8 residues
    # ("SLTTPPLL", "5tya"),  # 8 residues
    # ("VYSSGIPL", "6p86"),  # 8 residues
    # ("AQITMGMPY", "1e2l"),  # 9 residues
    # ("SAPLRVYVE", "1gx8"),  # 9 residues
    # ("TAGATSANE", "1m7y"),  # 9 residues
    # ("DACQGDSGG", "4y79"),  # 9 residues
    # ("LLDTGADDTV", "1zsf"),  # 10 residues
    # ("LIDTGADDTV", "2avo"),  # 10 residues
    # ("EDACQGDSGG", "2bok"),  # 10 residues
    # ("EDACQGDSGG", "2vwo"),  # 10 residues
    # ("ELISNSSDAL", "3b26"),  # 10 residues
    # ("YLVTHLMGAD", "3d83"),  # 10 residues
    # ("LLDTGADDTV", "3vf7"),  # 10 residues
    # ("LLDTGADDTV", "4mc1"),  # 10 residues
    # ("LLNTGADDTV", "5kqx"),  # 10 residues
    # ("LLNTGADDTV", "5kr2"),  # 10 residues
    # ("AKQRLKCASL", "6ezq"),  # 10 residues
    # ("HCSAGIGRSGT", "2qbs"),  # 11 residues
    # ("GLAWSYYIGYL", "4f5y"),  # 11 residues
    # ("FDGKGGILAHA", "5cxa"),  # 11 residues
    # ("MIITEYMENGA", "5nkd"),  # 11 residues
    # ("RNNGHSVQLTL", "6g98"),  # 11 residues
    # ("AFPAVSAGIYGC", "2bfq"),  # 12 residues
    # ("GAVEDGATMTFF", "2xxx"),  # 12 residues
    # ("MIITEYMENGAL", "5nkc"),  # 12 residues
    # ("ELISNSSDALDKI", "1yc4"),  # 13 residues
    # ("DYLEAYGKGGVKA", "4jpx"),  # 13 residues
    # ("RKLGRGKYSEVFE", "5cqu"),  # 13 residues
    # ("YLVTHLMGADLNNI", "3d7z"),  # 14 residues
    # ("VVLPYMKHGDLRNF", "4aoi"),  # 14 residues
    # ("VRDQAEHLKTAVQM", "4cig"),  # 14 residues
    # ("ILMELMAGGDLKSF", "4clj"),  # 14 residues
    # ("PVHTAVGTVGTAPL", "4fp1"),  # 14 residues
    # ("DYLEAYGKGGVKAK", "4jpy"),  # 14 residues
    # ("IEGLEGAGKTTARN", "4tmk"),  # 14 residues
    # ("MIITEYMENGALDK", "5nkb"),  # 14 residues
    # ("SLSRVMIHVFSDGV", "6udv"),  # 14 residues
]
