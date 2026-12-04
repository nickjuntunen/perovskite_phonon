"""Hand-made A-site lists for MP entries the structural check left without one
and where A can't be found by elimination (design_descriptors.assign_sublattices:
B listed, A not, and two or more cation elements on neither list).

perovskite_structure_check.py's CrystalNN undercounts the A-site CN in tilted
cells and then leaves A off both lists. With one unlisted cation element,
assign_sublattices takes it as A if its median ECoN to X is >= ECON_ELIM_MIN.
With two or more, the ECoN can't separate an unlisted B cation (octahedral,
ECoN ~6) from a tilted-cell A (5.9-7.5) -- the Ca-Mn oxides list only Mn as B,
so Ti/Cr/Al would read as A -- so each such entry is listed here, from the MP
structure's per-element ECoN (2026-12-04 audit). Only A is overridden; the
unlisted cations not named here (Ti, Cr, Al, Li, Mg, H in these entries) fall
through to the per-atom ECoN rule, which puts all of them on B (ECoN < 7.5).

Left out on purpose (not perovskites: the extra cations are oxyanion formers,
ECoN 3-4, and no cation sits in an A cage): mp-556653 Cd2BiAsO6, mp-1207861
VCd2BiO6, mp-1221444 Na2BrClO6, mp-755367 LiTa2CuO6. mp-695164 Ba8Ce7YHO24 needs
none: Ba reaches ECoN 7.5 under the per-atom rule.
"""

from __future__ import annotations

import pandas as pd

# material_id -> A-site elements, ";"-joined as in the metadata CSVs
A_SITE_OVERRIDES: dict[str, str] = {
    # MP sweep (metadata_stable.csv)
    "mp-1173097": "Ba;La",   # BaLa7Mg5Nb3O24     ECoN Ba 9.0, La 6.6 | Mg 5.9, Nb 6.0
    "mp-720199": "Ca;La",    # Ca6La14Mg7Ti13O60  Ca 7.2, La 7.3 | Mg 5.9, Ti 5.9
    "mp-1173608": "Na;La",   # NaLa5Mg4(WO6)4     Na 8.0, La 8.4
    "mp-1220776": "Na;La",   # NaLaMgTeO6         Na 8.6, La 7.7
    "mp-1173651": "Na;La",   # NaLaNiWO6          Na 8.2, La 8.3
    "mp-1220803": "Na;La",   # NaLaScSbO6         Na 8.1, La 6.5
    "mp-1220787": "Na;La",   # NaLaZr2O6          Na 7.0, La 5.4
    "mp-1173168": "Sr;La",   # SrLaTaNiO6         Sr 8.6, La 7.0
    "mp-39144": "Sr;Pr",     # SrLiPrTeO6         Sr 9.0, Pr 6.8 | Li 6.0 (listed B)
    # proposal pool (metadata_verified.csv, data/proposals/mp_pool_v1)
    "mp-1235116": "Sr",      # Sr4LiTb2(RuO6)2    Sr 7.4 | Li 3.8
    "mp-1235121": "Sr",      # Sr4LiTb2(RuO6)2    Sr 7.5 | Li 3.0
    "mp-1235258": "Sr",      # Sr4LiY2(RuO6)2     Sr 7.4 | Li 3.8
    "mp-1236252": "Sm",      # LiSm4V4O12         Sm 6.8 | Li 4.0
    "mp-695096": "La",       # La16Mg2Ga14O47     La 8.1 | Mg 4.9
    "mp-1247601": "Sr;Ca",   # SrCa7Mn7CrO23      Sr 7.9, Ca 7.4 | Cr 4.7
    "mp-1247610": "Sr;Ca",   # SrCa7TiMn7O23      Sr 7.9, Ca 7.5 | Ti 4.7
    "mp-1247613": "Ca",      # Ca8Mn7CrO22        Ca 6.6 | Cr 4.5
    "mp-1247615": "Ca",      # Ca4Mn3CrO11        Ca 6.5 | Cr 4.6
    "mp-1247619": "Ca",      # Ca8Mn6Al2O23       Ca 7.6 | Al 4.9
    "mp-1247628": "Ca",      # Ca8TiMn7O23        Ca 7.2 | Ti 4.7
    "mp-1247632": "Sr;Ca",   # SrCa7Mn8O23        Sr 7.7, Ca 7.5
    "mp-1247640": "Sr;Ca",   # SrCa3Mn4O11        Sr 7.6, Ca 7.2
    "mp-1247668": "Ca",      # Ca16Mn14Al2O45     Ca 7.2 | Al 4.8
    "mp-1247694": "Ca",      # Ca8TiMn7O22        Ca 6.6 | Ti 4.4
    "mp-1247697": "Ca",      # Ca16Mn14Al2O47     Ca 7.6 | Al 4.9
    "mp-1247717": "Ca",      # Ca4Mn3AlO11        Ca 7.1 | Al 4.4
    "mp-1247725": "Ca",      # Ca4TiMn3O11        Ca 6.5 | Ti 4.3
    "mp-1268192": "Sr;Ca",   # SrCa7Mn8O22        Sr 7.3, Ca 6.8
    "mp-1268193": "Ca",      # Ca8Mn7CrO23        Ca 7.3 | Cr 5.1
}


def apply_site_overrides(df: pd.DataFrame, id_col: str = "material_id", a_col: str = "a_sites") -> pd.DataFrame:
    """A copy of df with a_col set from A_SITE_OVERRIDES where the row's id is
    listed and a_col is empty (NaN or ""); a non-empty list is never replaced."""
    df = df.copy()
    ids = df[id_col].map(A_SITE_OVERRIDES)
    empty = df[a_col].isna() | (df[a_col].astype(str).str.strip() == "")
    fill = ids.notna() & empty
    if fill.any():
        if df[a_col].dtype != object:
            df[a_col] = df[a_col].astype(object)
        df.loc[fill, a_col] = ids[fill]
    return df
